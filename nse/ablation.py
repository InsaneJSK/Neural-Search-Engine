"""Four-way frozen-candidate ablation and offline statistical replay.

No web requests are made by this module. Local inference is explicit. Published
fixtures are immutable; every run writes to a separate, locked output directory.
"""

import argparse
import importlib.metadata
import json
import math
import random
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

from .evaluation import (
    OllamaJudge,
    file_hash,
    fingerprint,
    judge,
    load_snapshot,
    metrics,
    now,
    pin,
    rank_snapshot,
    read,
    run_lock,
    save,
    validate_judgment,
)
from .search import validate_scores

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "evals/fixtures/ablation-100"
REFERENCE = ROOT / "evals/results/2026-11-30-ablation/report.json"
METHODS = ("provider", "bi_encoder", "cross_encoder", "direct_cross_encoder")
SEED = 20261130


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_fixture(directory=FIXTURE):
    checksums = read(directory / "checksums.json")
    require(
        set(checksums) == {"records.jsonl", "metadata.json", "queries.json"},
        "Unexpected fixture inventory",
    )
    for name, expected in checksums.items():
        require(
            file_hash(directory / name) == expected,
            f"Fixture checksum mismatch: {name}",
        )
    meta = read(directory / "metadata.json")
    records = [
        json.loads(line)
        for line in (directory / "records.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    require(
        [r["query"] for r in records]
        == meta["manifest"]["queries"]
        == read(directory / "queries.json"),
        "Fixture queries do not match the manifest",
    )
    require(
        fingerprint(meta["manifest"]["queries"])
        == meta["protocol"]["query_set_sha256"],
        "Query set changed after protocol freeze",
    )
    return meta, records


def initialize(root, *, replay=False, fresh_judge=False):
    meta, records = load_fixture()
    identity = {
        "mode": "replay" if replay else "inference",
        "fresh_judge": fresh_judge,
        "fixture": read(FIXTURE / "checksums.json"),
    }
    if not (root / "ablation-run.json").exists():
        require(
            not any(p.name != ".running" for p in root.iterdir()),
            "Use an empty output directory; existing experiments are never overwritten",
        )
    pin(root / "ablation-run.json", identity)
    for name in ("manifest", "protocol"):
        pin(root / (name + ".json"), meta[name])
    if not fresh_judge:
        pin(root / "judge.json", meta["judge"])
    if replay:
        for name in ("ranker", "benchmark-plan", "benchmark-results"):
            pin(root / (name + ".json"), meta[name])
    for record in records:
        qid = record["query"]["id"]
        pin(root / "snapshots" / (qid + ".json"), record["snapshot"])
        if replay:
            pin(root / "rankings" / (qid + ".json"), record["ranking"])
        if not fresh_judge:
            for cid, value in record["judgments"].items():
                pin(root / "judgments" / qid / (cid + ".json"), value)
    return meta["manifest"]


def check_ranking(snapshot, ranked, ranker_hash):
    require(
        ranked["snapshot_hash"] == fingerprint(snapshot),
        "Snapshot changed after ranking",
    )
    require(ranked["ranker_hash"] == ranker_hash, "Ranking provenance mismatch")
    ids = [c["id"] for c in snapshot["candidates"]]
    require(len(ids) == len(set(ids)), "Duplicate candidate IDs")
    for field in ("dense_scores", "direct_cross_scores"):
        require(
            set(ranked[field]) == set(ids), "Score coverage differs from candidate pool"
        )
        validate_scores(list(ranked[field].values()), len(ids))
    dense = sorted(ids, key=lambda cid: ranked["dense_scores"][cid], reverse=True)
    require(
        set(ranked["cross_scores"]) == set(dense[:10]),
        "Cross scores differ from dense shortlist",
    )
    validate_scores(list(ranked["cross_scores"].values()), min(10, len(ids)))
    expected = {
        "provider": ids[:5],
        "bi_encoder": dense[:5],
        "cross_encoder": sorted(
            dense[:10], key=lambda cid: ranked["cross_scores"][cid], reverse=True
        )[:5],
        "direct_cross_encoder": sorted(
            ids, key=lambda cid: ranked["direct_cross_scores"][cid], reverse=True
        )[:5],
    }
    require(ranked["rankings"] == expected, "Rank orders do not match the saved scores")


def check_judgment(snapshot, judgment, judge_hash):
    require(
        judgment["snapshot_hash"] == fingerprint(snapshot),
        "Snapshot changed after grading",
    )
    require(judgment["judge_hash"] == judge_hash, "Judge provenance mismatch")
    validate_judgment(judgment["judgment"])
    raw = judgment["raw_response"]
    require(
        raw["done"] is True and raw["done_reason"] == "stop",
        "Incomplete judge response",
    )
    require(
        json.loads(raw["message"]["content"]) == judgment["judgment"],
        "Grade differs from raw response",
    )


def rank_four(snapshot, ranker, config):
    """Use the actual production cascade, then evaluate direct cross-ranking separately."""
    record = rank_snapshot(snapshot, ranker, config)
    rows = snapshot["candidates"]
    start = time.perf_counter()
    scores = (
        ranker.cross_scores(snapshot["query"], [r["snippet"] for r in rows])
        if rows
        else []
    )
    elapsed = 1000 * (time.perf_counter() - start)
    validate_scores(scores, len(rows))
    order = sorted(range(len(rows)), key=lambda i: scores[i], reverse=True)
    record["rankings"]["direct_cross_encoder"] = [
        rows[i]["id"] for i in order[: config["top"]]
    ]
    record["direct_cross_scores"] = {r["id"]: s for r, s in zip(rows, scores)}
    record["timings_ms"]["direct_cross_encoder_ms"] = elapsed
    return record


def model_provenance(models_dir):
    import torch

    from .artifacts import find_checkpoint

    locations = {
        kind: find_checkpoint(models_dir / kind, kind)
        for kind in ("retriever", "reranker")
    }
    prov = {
        "files": {
            kind: {
                p.name: file_hash(p)
                for p in sorted(location.iterdir())
                if p.suffix in {".json", ".safetensors"}
            }
            for kind, location in locations.items()
        },
        "code": {
            name: file_hash(ROOT / "nse" / name)
            for name in (
                "models.py",
                "search.py",
                "providers.py",
                "evaluation.py",
                "ablation.py",
            )
        },
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("torch", "transformers", "safetensors")
        },
        "device": "cpu",
        "torch_threads": torch.get_num_threads(),
    }
    return locations, prov


def rank_all(root, run, models_dir):
    from .models import NeuralRanker

    require(
        read(root / "ablation-run.json")["mode"] == "inference",
        "Use init with a new output for inference",
    )
    locations, prov = model_provenance(models_dir)
    require(
        prov["files"] == load_fixture()[0]["ranker"]["files"],
        "Checkpoint hashes differ from the published experiment",
    )
    pin(root / "ranker.json", prov)
    ranker = None
    for q in run["queries"]:
        snapshot = load_snapshot(
            root / "snapshots" / (q["id"] + ".json"), q, run["config"]["provider"]
        )
        dest = root / "rankings" / (q["id"] + ".json")
        if dest.exists():
            check_ranking(snapshot, read(dest), fingerprint(prov))
            continue
        if ranker is None:
            ranker = NeuralRanker(locations["retriever"], locations["reranker"], "cpu")
        record = rank_four(snapshot, ranker, run["config"])
        record.update(ranker_hash=fingerprint(prov), at=now())
        save(dest, record)
        print(f"Ranked {q['id']}", flush=True)


def paired(rows, a, b, metric, seed):
    import numpy as np

    selected = [
        q
        for q in rows
        if q["methods"][a][metric] is not None and q["methods"][b][metric] is not None
    ]
    if not selected:
        return None
    deltas = np.array(
        [q["methods"][a][metric] - q["methods"][b][metric] for q in selected]
    )
    families = sorted({q["family"] for q in selected})
    sums = np.array(
        [sum(d for d, q in zip(deltas, selected) if q["family"] == f) for f in families]
    )
    sizes = np.array([sum(q["family"] == f for q in selected) for f in families])
    rng = np.random.default_rng(seed)
    bootstrap, exceed = [], 0
    for _ in range(100):
        samples = rng.integers(0, len(families), size=(1000, len(families)))
        bootstrap.extend(
            (sums[samples].sum(axis=1) / sizes[samples].sum(axis=1)).tolist()
        )
        null = (rng.choice([-1, 1], size=(1000, len(families))) * sums).sum(
            axis=1
        ) / len(selected)
        exceed += int(np.sum(abs(null) >= abs(deltas.mean()) - 1e-12))
    return {
        "a": a,
        "b": b,
        "metric": metric,
        "queries": len(selected),
        "families": len(families),
        "delta": float(deltas.mean()),
        "cluster_bootstrap_95_ci": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
        "cluster_sign_flip_p": (exceed + 1) / 100001,
        "wins": int(sum(deltas > 1e-12)),
        "ties": int(sum(abs(deltas) <= 1e-12)),
        "losses": int(sum(deltas < -1e-12)),
    }


def summarize(rows):
    if not rows:
        return {"queries": 0}
    aggregate = {}
    for m in METHODS:
        aggregate[m] = {}
        for metric in ("ndcg", "precision"):
            values = [
                q["methods"][m][metric]
                for q in rows
                if q["methods"][m][metric] is not None
            ]
            aggregate[m][metric] = statistics.mean(values) if values else None
            aggregate[m][metric + "_queries"] = len(values)
    comparisons = []
    for i, a in enumerate(METHODS):
        for b in METHODS[:i]:
            for metric in ("ndcg", "precision"):
                value = paired(rows, a, b, metric, SEED + len(comparisons))
                if value:
                    comparisons.append(value)
    last = 0
    for i, c in enumerate(sorted(comparisons, key=lambda c: c["cluster_sign_flip_p"])):
        last = min(1, max(last, (len(comparisons) - i) * c["cluster_sign_flip_p"]))
        c["holm_p"] = last
    return {"queries": len(rows), "aggregate": aggregate, "comparisons": comparisons}


def report_all(root, run):
    judged_hash = (
        fingerprint(read(root / "judge.json"))
        if (root / "judge.json").exists()
        else None
    )
    ranker_hash = (
        fingerprint(read(root / "ranker.json"))
        if (root / "ranker.json").exists()
        else None
    )
    rows, exclusions, all_grades, review, review_key = [], [], [], [], {}
    rng = random.Random(SEED)
    for q in run["queries"]:
        sp, rp = (
            root / "snapshots" / f"{q['id']}.json",
            root / "rankings" / f"{q['id']}.json",
        )
        if not sp.exists():
            exclusions.append({"id": q["id"], "reason": "capture unavailable"})
            continue
        snapshot = load_snapshot(sp, q, run["config"]["provider"])
        candidates = snapshot["candidates"]
        if candidates:
            candidate = rng.choice(candidates)
            item = fingerprint([q["id"], candidate["id"], "human-review"])[:16]
            review.append(
                {
                    "item_id": item,
                    "query": q["query"],
                    "snippet": candidate["snippet"],
                    "human_grade": None,
                    "note": "",
                }
            )
            review_key[item] = {"query_id": q["id"], "candidate_id": candidate["id"]}
        if not candidates:
            exclusions.append({"id": q["id"], "reason": "empty snapshot"})
            continue
        if not rp.exists():
            exclusions.append({"id": q["id"], "reason": "ranking unavailable"})
            continue
        ranking = read(rp)
        check_ranking(snapshot, ranking, ranker_hash)
        grades = {}
        for c in candidates:
            jp = root / "judgments" / q["id"] / f"{c['id']}.json"
            if jp.exists():
                judgment = read(jp)
                check_judgment(snapshot, judgment, judged_hash)
                grades[c["id"]] = validate_judgment(judgment["judgment"])["grade"]
        all_grades.extend(grades.values())
        if len(grades) != len(candidates):
            exclusions.append(
                {
                    "id": q["id"],
                    "reason": "judgments incomplete",
                    "graded": len(grades),
                    "candidates": len(candidates),
                }
            )
            continue
        for m in METHODS:
            order = ranking["rankings"][m]
            require(
                len(order) == min(5, len(candidates))
                and len(set(order)) == len(order)
                and set(order) <= set(grades),
                "Invalid ranked IDs",
            )
        dense_order = sorted(
            grades, key=lambda cid: ranking["dense_scores"][cid], reverse=True
        )
        relevant = sum(g >= 2 for g in grades.values())
        shortlist_relevant = sum(grades[cid] >= 2 for cid in dense_order[:10])
        row = {
            **q,
            "candidate_count": len(candidates),
            "methods": {m: metrics(ranking["rankings"][m], grades, 5) for m in METHODS},
            "shortlist_relevant_retention": shortlist_relevant / relevant
            if relevant
            else None,
            "shortlist_oracle_ndcg_at_5": metrics(
                sorted(dense_order[:10], key=lambda cid: grades[cid], reverse=True),
                grades,
                5,
            )["ndcg"],
            "relevant_candidates_discarded": relevant - shortlist_relevant,
            "timings_ms": ranking["timings_ms"],
        }
        rows.append(row)
    rng.shuffle(review)
    # Preserve user-entered grades if later captures expand a partial packet.
    if (root / "human-review.json").exists():
        previous = {r["item_id"]: r for r in read(root / "human-review.json")}
        for item in review:
            if item["item_id"] in previous:
                old = previous[item["item_id"]]
                require(
                    old["query"] == item["query"] and old["snippet"] == item["snippet"],
                    "Human-review item changed",
                )
                require(
                    old["human_grade"] is None
                    or (
                        type(old["human_grade"]) is int
                        and old["human_grade"] in range(4)
                    ),
                    "Invalid human grade",
                )
                item["human_grade"], item["note"] = old["human_grade"], old["note"]
    save(root / "human-review.json", review)
    save(root / "human-review-key.json", review_key)
    result = {
        "created_at": now(),
        "status": "complete" if len(rows) == len(run["queries"]) else "partial",
        "label_source": "local_llm_unvalidated",
        "requested_queries": len(run["queries"]),
        "completed_queries": len(rows),
        "candidate_judgments": len(all_grades),
        "grade_counts": dict(Counter(all_grades)),
        "protocol_hash": fingerprint(read(root / "protocol.json")),
        "query_set_hash": fingerprint(run["queries"]),
        "cohorts": {
            c: summarize([r for r in rows if r["cohort"] == c])
            for c in sorted({q["cohort"] for q in run["queries"]})
        },
        "combined": summarize(rows),
        "exclusions": exclusions,
        "per_query": rows,
        "human_grades_completed": sum(
            r["human_grade"] is not None for r in read(root / "human-review.json")
        ),
    }
    # The categories have ten requested queries each. Small subgroup results are descriptive.
    result["categories"] = {
        cat: {
            "completed": sum(r["category"] == cat for r in rows),
            "ndcg": {
                m: statistics.mean(v)
                if (
                    v := [
                        r["methods"][m]["ndcg"]
                        for r in rows
                        if r["category"] == cat and r["methods"][m]["ndcg"] is not None
                    ]
                )
                else None
                for m in METHODS
            },
        }
        for cat in sorted({q["category"] for q in run["queries"]})
    }
    ceiling = [
        r["shortlist_oracle_ndcg_at_5"]
        for r in rows
        if r["shortlist_oracle_ndcg_at_5"] is not None
    ]
    result["shortlist_diagnostic"] = {
        "mean_best_possible_ndcg_at_5": statistics.mean(ceiling) if ceiling else None,
        "queries_losing_ideal_top5_gain": sum(v < 1 - 1e-12 for v in ceiling),
        "queries_with_defined_ideal": len(ceiling),
        "interpretation": "Oracle sorting within the bi-encoder top 10, normalized against the full frozen pool. Losing relevant candidates alone does not prove top-5 quality is constrained.",
    }
    save(root / "report.json", result)
    return result


def secondary_agreement(root):
    meta, _ = load_fixture()
    items = meta["blind-items"]
    require(
        fingerprint(items) == meta["secondary-protocol"]["sample_hash"],
        "Secondary sample changed",
    )
    key = meta["blind-key"]
    reviews = meta["secondary-grades"]
    require(
        len(reviews) == len({r["item_id"] for r in reviews}) == 100,
        "Secondary review incomplete",
    )
    matrix = [[0] * 4 for _ in range(4)]
    pairs = []
    for r in reviews:
        item = items[r["index"]]
        require(item["item_id"] == r["item_id"], "Secondary label identity mismatch")
        validate_judgment({k: r[k] for k in ("grade", "reason")})
        identity = key[r["item_id"]]
        source = (
            root
            / "judgments"
            / identity["query_id"]
            / f"{identity['candidate_id']}.json"
        )
        if not source.exists():
            raise ValueError(
                "Primary sample is still incomplete; wait rather than report selective agreement."
            )
        primary = read(source)
        require(
            primary["snapshot_hash"] == identity["snapshot_hash"],
            "Secondary snapshot mismatch",
        )
        p, s = primary["judgment"]["grade"], r["grade"]
        matrix[p][s] += 1
        pairs.append(
            {
                **item,
                **identity,
                "qwen_grade": p,
                "qwen_reason": primary["judgment"]["reason"],
                "secondary_grade": s,
                "secondary_reason": r["reason"],
            }
        )
    row_totals = [sum(row) for row in matrix]
    column_totals = [sum(matrix[i][j] for i in range(4)) for j in range(4)]
    observed = sum(
        ((i - j) ** 2 / 9) * matrix[i][j] / 100 for i in range(4) for j in range(4)
    )
    expected = sum(
        ((i - j) ** 2 / 9) * row_totals[i] * column_totals[j] / 10000
        for i in range(4)
        for j in range(4)
    )
    result = {
        "sample_items": 100,
        "human_validation": False,
        "reviewers": [
            "Qwen3:4b (local)",
            "Codex assistant in this session (hosted checkpoint unavailable)",
        ],
        "selection": "One seeded random candidate per query; secondary review blinded to ranking and Qwen labels.",
        "exact_agreement": sum(p["qwen_grade"] == p["secondary_grade"] for p in pairs)
        / 100,
        "within_one_agreement": sum(
            abs(p["qwen_grade"] - p["secondary_grade"]) <= 1 for p in pairs
        )
        / 100,
        "binary_relevance_agreement": sum(
            (p["qwen_grade"] >= 2) == (p["secondary_grade"] >= 2) for p in pairs
        )
        / 100,
        "quadratic_weighted_kappa": 1 - observed / expected if expected else None,
        "mean_qwen_minus_secondary_grade": sum(
            p["qwen_grade"] - p["secondary_grade"] for p in pairs
        )
        / 100,
        "qwen_higher": sum(p["qwen_grade"] > p["secondary_grade"] for p in pairs),
        "qwen_lower": sum(p["qwen_grade"] < p["secondary_grade"] for p in pairs),
        "confusion_rows_qwen_columns_secondary": matrix,
        "limitations": [
            "Agreement is not correctness; neither reviewer is human ground truth.",
            "Only 100 of 1951 labels cross-checked; not a complete second ranking evaluation.",
            "Manual assistant review is not reproducible as a pinned API-model inference run.",
        ],
        "items": pairs,
    }
    save(root / "judge-agreement.json", result)
    return result


NEURAL_METHODS = METHODS[1:]


def prepare_benchmark(root):
    queries = read(root / "manifest.json")["queries"]
    rng = random.Random(SEED + 10)
    sample = [
        rng.choice([q["id"] for q in queries if q["category"] == category])
        for category in sorted({q["category"] for q in queries})
    ]
    plan = {
        "created_at": now(),
        "queries": sample,
        "selection": "One seeded random query per category, chosen without using latency or relevance scores.",
        "seed": SEED + 10,
        "repeats": 3,
        "methods": list(NEURAL_METHODS),
        "ordering": "Each query uses a shuffled base method order, cyclically rotated over three repeats so each method occurs once in each position.",
        "scope": "CPU inference including tokenization and sorting, excluding model startup, fetching and answer generation.",
        "precondition": "No local judge request is running during this benchmark.",
        "limitations": "10 curated queries and 3 repeats; exploratory performance check on this PC, not a deployment service-level guarantee.",
    }
    pin(root / "benchmark-plan.json", plan)
    print("Frozen benchmark sample:", sample)


def benchmark(root, models_dir):
    from .models import NeuralRanker

    locations, prov = model_provenance(models_dir)
    require(
        prov == read(root / "ranker.json"),
        "Ranker changed since ranking; use a new output",
    )
    if not (root / "benchmark-plan.json").exists():
        prepare_benchmark(root)
    plan = read(root / "benchmark-plan.json")
    if (root / "benchmark-results.json").exists():
        previous = read(root / "benchmark-results.json")
        check_benchmark(plan, previous)
        print("Reusing the saved balanced timing result; no new measurements run.")
        return
    snapshots = {
        qid: read(root / "snapshots" / f"{qid}.json") for qid in plan["queries"]
    }
    ranker = NeuralRanker(locations["retriever"], locations["reranker"], "cpu")
    config = read(root / "manifest.json")["config"]
    rng = random.Random(plan["seed"])
    sample = list(plan["queries"])
    rng.shuffle(sample)

    def evaluate(method, snap):
        passages = [c["snippet"] for c in snap["candidates"]]
        if method == "cross_encoder":
            return rank_snapshot(snap, ranker, config)["rankings"]["cross_encoder"]
        scores = (ranker.bi_scores if method == "bi_encoder" else ranker.cross_scores)(
            snap["query"], passages
        )
        order = sorted(range(len(passages)), key=lambda i: scores[i], reverse=True)[:5]
        return [snap["candidates"][i]["id"] for i in order]

    # Warm both models and all paths before measuring; no quality-based sample selection.
    for method in NEURAL_METHODS:
        evaluate(method, snapshots[sample[0]])
    rows = []
    for qid in sample:
        base = list(NEURAL_METHODS)
        rng.shuffle(base)
        expected = read(root / "rankings" / f"{qid}.json")["rankings"]
        for repeat in range(3):
            order = base[repeat:] + base[:repeat]
            for position, method in enumerate(order):
                start = time.perf_counter()
                result = evaluate(method, snapshots[qid])
                elapsed = 1000 * (time.perf_counter() - start)
                require(
                    result == expected[method],
                    "Ranking changed during timing benchmark",
                )
                rows.append(
                    {
                        "query_id": qid,
                        "repeat": repeat,
                        "position": position,
                        "method": method,
                        "ms": elapsed,
                    }
                )
        print(f"Benchmarked {qid}: 3 balanced repeats", flush=True)
    result = timing_summary(plan, rows)
    pin(root / "benchmark-results.json", result)
    print("Benchmark mean ms:", result["mean_ms"])


def timing_summary(plan, rows):
    means = {
        method: statistics.mean([r["ms"] for r in rows if r["method"] == method])
        for method in NEURAL_METHODS
    }
    medians = {
        qid: {
            m: statistics.median(
                r["ms"] for r in rows if r["query_id"] == qid and r["method"] == m
            )
            for m in NEURAL_METHODS
        }
        for qid in dict.fromkeys(r["query_id"] for r in rows)
    }
    import numpy as np

    delta = np.array(
        [m["direct_cross_encoder"] - m["cross_encoder"] for m in medians.values()]
    )
    draws = delta[
        np.random.default_rng(plan["seed"]).integers(
            0, len(delta), size=(100000, len(delta))
        )
    ].mean(axis=1)
    paired = {
        "comparison": "direct_cross_encoder minus cross_encoder",
        "unit": "milliseconds",
        "per_query_statistic": "median of 3 balanced repeats",
        "queries": len(medians),
        "mean_delta": float(delta.mean()),
        "paired_query_bootstrap_95_ci": np.quantile(draws, [0.025, 0.975]).tolist(),
        "direct_faster_queries": int(sum(delta < 0)),
    }
    return {
        "plan_hash": fingerprint(plan),
        "rows": rows,
        "mean_ms": means,
        "per_query_median_ms": medians,
        "paired_comparison": paired,
    }


def compare_values(actual, expected, path="result"):
    """Allow float round-off, but never missing fields or changed counts/orders."""
    if isinstance(expected, dict):
        require(
            isinstance(actual, dict) and actual.keys() == expected.keys(),
            f"{path}: keys differ",
        )
        for key in expected:
            compare_values(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, list):
        require(
            isinstance(actual, list) and len(actual) == len(expected),
            f"{path}: lengths differ",
        )
        for i, (a, b) in enumerate(zip(actual, expected)):
            compare_values(a, b, f"{path}[{i}]")
    elif isinstance(expected, float):
        require(
            isinstance(actual, (int, float))
            and math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12),
            f"{path}: numeric value differs",
        )
    else:
        require(actual == expected, f"{path}: value differs")


def check_benchmark(plan, result):
    rows = result["rows"]
    require(result["plan_hash"] == fingerprint(plan), "Benchmark plan changed")
    require(
        plan["repeats"] == 3 and tuple(plan["methods"]) == NEURAL_METHODS,
        "Unexpected timing protocol",
    )
    require(len(rows) == len(plan["queries"]) * 9, "Incomplete timing run")
    require(
        {r["query_id"] for r in rows} == set(plan["queries"]), "Timing sample changed"
    )
    require(all(math.isfinite(r["ms"]) and r["ms"] > 0 for r in rows), "Invalid timing")
    for qid in plan["queries"]:
        for method in NEURAL_METHODS:
            group = [r for r in rows if r["query_id"] == qid and r["method"] == method]
            require(
                len(group) == 3
                and {r["repeat"] for r in group} == {0, 1, 2}
                and {r["position"] for r in group} == {0, 1, 2},
                "Unbalanced timing order",
            )
        for repeat in range(3):
            group = [r for r in rows if r["query_id"] == qid and r["repeat"] == repeat]
            require(
                len(group) == 3 and {r["position"] for r in group} == {0, 1, 2},
                "Invalid method positions within repeat",
            )
    compare_values(result, timing_summary(plan, rows), "benchmark")


def verify(root, run):
    """Independent DCG calculation plus coverage, provenance and timing checks."""
    report = read(root / "report.json")
    require(
        report["status"] == "complete" and not report["exclusions"],
        "Report is incomplete",
    )
    require(
        report["query_set_hash"] == fingerprint(run["queries"]),
        "Report query set changed",
    )
    require(
        report["protocol_hash"] == fingerprint(read(root / "protocol.json")),
        "Report protocol changed",
    )
    rows = {q["id"]: q for q in report["per_query"]}
    require(
        len(rows)
        == len(run["queries"])
        == report["completed_queries"]
        == report["requested_queries"],
        "Report coverage mismatch",
    )
    label_count, metric_count = 0, 0
    judge_hash = fingerprint(read(root / "judge.json"))
    ranker_hash = fingerprint(read(root / "ranker.json"))
    for q in run["queries"]:
        snapshot = load_snapshot(
            root / "snapshots" / (q["id"] + ".json"), q, run["config"]["provider"]
        )
        ranked = read(root / "rankings" / (q["id"] + ".json"))
        check_ranking(snapshot, ranked, ranker_hash)
        grades = {}
        for c in snapshot["candidates"]:
            value = read(root / "judgments" / q["id"] / (c["id"] + ".json"))
            check_judgment(snapshot, value, judge_hash)
            grades[c["id"]] = value["judgment"]["grade"]
        label_count += len(grades)
        ideal = math.fsum(
            (2**grade - 1) / math.log2(i + 2)
            for i, grade in enumerate(sorted(grades.values(), reverse=True)[:5])
        )
        for method in METHODS:
            selected = [grades[cid] for cid in ranked["rankings"][method]]
            gain = math.fsum(
                (2**grade - 1) / math.log2(i + 2) for i, grade in enumerate(selected)
            )
            expected = {
                "ndcg": gain / ideal if ideal else None,
                "precision": len([g for g in selected if g >= 2]) / 5,
            }
            compare_values(
                rows[q["id"]]["methods"][method], expected, q["id"] + "." + method
            )
            metric_count += 2
    require(label_count == report["candidate_judgments"], "Report label count differs")
    timings = 0
    if (root / "benchmark-results.json").exists():
        result = read(root / "benchmark-results.json")
        check_benchmark(read(root / "benchmark-plan.json"), result)
        timings = len(result["rows"])
    original_rankings = 0
    if read(root / "ablation-run.json")["mode"] == "replay":
        expected = read(REFERENCE)
        compare_values(
            {
                k: v
                for k, v in report.items()
                if k not in {"created_at", "human_grades_completed"}
            },
            {
                k: v
                for k, v in expected.items()
                if k not in {"created_at", "human_grades_completed"}
            },
            "published report",
        )
        for record in load_fixture()[1]:
            for method, order in record.get("original_rankings", {}).items():
                require(
                    record["ranking"]["rankings"][method] == order,
                    "Original ranking changed",
                )
                original_rankings += 1
    result = {
        "verified_queries": len(rows),
        "verified_candidate_judgments": label_count,
        "independently_recomputed_metric_values": metric_count,
        "unchanged_original_rankings": original_rankings,
        "verified_balanced_timing_runs": timings,
        "analysis_runtime": {
            "python": sys.version.split()[0],
            "numpy": importlib.metadata.version("numpy"),
        },
    }
    save(root / "integrity-audit.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=["replay", "init", "rank", "judge", "report", "benchmark", "verify"],
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / ".cache/nse/evals/ablation-replay"
    )
    parser.add_argument("--models-dir", type=Path, default=ROOT / ".cache/nse/models")
    parser.add_argument(
        "--fresh-judge",
        action="store_true",
        help="With init only: omit cached grades for a fresh local judge run",
    )
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument("--judge-model", default="qwen3:4b")
    args = parser.parse_args(argv)
    root = args.output.resolve()
    try:
        require(
            not root.is_relative_to(ROOT / "evals"),
            "Output must not be inside the published evals directory",
        )
        require(
            not args.fresh_judge or args.stage == "init",
            "--fresh-judge is only valid with init",
        )
        with run_lock(root):
            if args.stage in {"init", "replay"}:
                run = initialize(
                    root, replay=args.stage == "replay", fresh_judge=args.fresh_judge
                )
            else:
                run = read(root / "manifest.json")
                require(
                    run == load_fixture()[0]["manifest"],
                    "Run manifest differs from frozen experiment",
                )
                require(
                    read(root / "ablation-run.json")["fixture"]
                    == read(FIXTURE / "checksums.json"),
                    "Fixture changed",
                )
            if args.stage == "rank":
                rank_all(root, run, args.models_dir)
            elif args.stage == "judge":
                identity = read(root / "ablation-run.json")
                require(
                    identity["mode"] == "inference" and identity["fresh_judge"],
                    "Initialize a new output with --fresh-judge before local judging",
                )
                judge(root, run, OllamaJudge(args.ollama_url, args.judge_model))
                missing = 0
                judge_hash = fingerprint(read(root / "judge.json"))
                for q in run["queries"]:
                    snapshot = load_snapshot(
                        root / "snapshots" / (q["id"] + ".json"),
                        q,
                        run["config"]["provider"],
                    )
                    for candidate in snapshot["candidates"]:
                        path = (
                            root / "judgments" / q["id"] / (candidate["id"] + ".json")
                        )
                        if path.exists():
                            check_judgment(snapshot, read(path), judge_hash)
                        else:
                            missing += 1
                require(
                    missing == 0,
                    f"{missing} judgments incomplete; rerun judge to resume",
                )
            elif args.stage == "benchmark":
                require(
                    read(root / "ablation-run.json")["mode"] == "inference",
                    "Use a fresh inference run for timing",
                )
                benchmark(root, args.models_dir)
            if args.stage in {"report", "replay"}:
                print(
                    "Computing metrics and 100,000 paired cluster resamples per comparison...",
                    flush=True,
                )
                result = report_all(root, run)
                print(
                    json.dumps(
                        {
                            k: result[k]
                            for k in (
                                "status",
                                "completed_queries",
                                "candidate_judgments",
                            )
                        }
                    ),
                    flush=True,
                )
                if result["status"] != "complete":
                    return 1
                if not read(root / "ablation-run.json")["fresh_judge"]:
                    secondary_agreement(root)
            if args.stage in {"verify", "replay"}:
                print(json.dumps(verify(root, run), indent=2), flush=True)
            print(f"Artifacts: {root}", flush=True)
        return 0
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print(f"Ablation failed: {exc}", file=sys.stderr)
        return 1
