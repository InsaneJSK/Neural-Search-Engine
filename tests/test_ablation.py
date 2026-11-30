import copy
import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from nse.ablation import (
    FIXTURE,
    check_benchmark,
    check_judgment,
    check_ranking,
    fingerprint,
    initialize,
    load_fixture,
    main,
    paired,
    rank_four,
    read,
    report_all,
    save,
)


class FakeRanker:
    def bi_scores(self, query, snippets):
        return [10.0 - int(s) for s in snippets]

    def cross_scores(self, query, snippets):
        return [100.0 if s == "10" else 10.0 - int(s) for s in snippets]


class AblationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta, cls.records = load_fixture()

    def test_direct_cross_can_recover_candidate_pruned_by_dense_stage(self):
        candidates = [
            {
                "id": str(i),
                "title": str(i),
                "url": f"https://example.com/{i}",
                "snippet": str(i),
                "search_rank": i + 1,
            }
            for i in range(11)
        ]
        snapshot = {"query": "test", "candidates": candidates, "fetch_ms": 0}
        result = rank_four(
            snapshot,
            FakeRanker(),
            {"provider": "tavily", "max_results": 20, "rerank": 10, "top": 5},
        )
        self.assertNotIn("10", result["rankings"]["cross_encoder"])
        self.assertEqual(result["rankings"]["direct_cross_encoder"][0], "10")
        self.assertEqual(len(result["dense_scores"]), 11)
        self.assertEqual(len(result["cross_scores"]), 10)
        self.assertEqual(len(result["direct_cross_scores"]), 11)
        result["ranker_hash"] = "test"
        check_ranking(snapshot, result, "test")

    def test_direct_cross_rejects_nonfinite_scores(self):
        snapshot = self.records[1]["snapshot"]

        class Passages:
            def bi_scores(self, query, snippets):
                return list(range(len(snippets)))

            def cross_scores(self, query, snippets):
                return [float("nan") if len(snippets) > 10 else 1.0] * len(snippets)

        with self.assertRaises(ValueError):
            rank_four(snapshot, Passages(), self.meta["manifest"]["config"])

    def test_score_and_rank_tampering_are_rejected(self):
        source = self.records[0]
        for mutation in ("missing_score", "changed_order", "changed_provenance"):
            ranked = copy.deepcopy(source["ranking"])
            if mutation == "missing_score":
                ranked["direct_cross_scores"].pop(
                    next(iter(ranked["direct_cross_scores"]))
                )
            elif mutation == "changed_order":
                ranked["rankings"]["provider"].reverse()
            else:
                ranked["ranker_hash"] = "changed"
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                check_ranking(
                    source["snapshot"], ranked, fingerprint(self.meta["ranker"])
                )

    def test_incomplete_or_altered_judge_response_is_rejected(self):
        source = self.records[0]
        original = next(iter(source["judgments"].values()))
        for mutation in ("truncated", "wrong_grade", "different_judge"):
            value = copy.deepcopy(original)
            if mutation == "truncated":
                value["raw_response"]["done_reason"] = "length"
            elif mutation == "wrong_grade":
                value["judgment"]["grade"] = (value["judgment"]["grade"] + 1) % 4
            else:
                value["judge_hash"] = "different"
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                check_judgment(
                    source["snapshot"], value, fingerprint(self.meta["judge"])
                )

    def test_missing_label_is_excluded_instead_of_becoming_zero(self):
        source = self.records[0]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ("judge", "ranker", "protocol"):
                save(root / (name + ".json"), self.meta[name])
            qid = source["query"]["id"]
            save(root / "snapshots" / (qid + ".json"), source["snapshot"])
            save(root / "rankings" / (qid + ".json"), source["ranking"])
            for cid, value in list(source["judgments"].items())[1:]:
                save(root / "judgments" / qid / (cid + ".json"), value)
            run = {**self.meta["manifest"], "queries": [source["query"]]}
            report = report_all(root, run)
            self.assertEqual(report["status"], "partial")
            self.assertEqual(report["completed_queries"], 0)
            self.assertEqual(report["exclusions"][0]["reason"], "judgments incomplete")
            self.assertEqual(report["combined"], {"queries": 0})

    def test_cluster_resampling_keeps_related_queries_together(self):
        rows = [
            {"family": family, "methods": {"a": {"ndcg": a}, "b": {"ndcg": 0.0}}}
            for family, a in [("same", 1.0), ("same", -1.0), ("other", 0.0)]
        ]
        result = paired(rows, "a", "b", "ndcg", 42)
        self.assertEqual(result["queries"], 3)
        self.assertEqual(result["families"], 2)
        self.assertEqual(result["cluster_bootstrap_95_ci"], [0.0, 0.0])
        self.assertEqual(result["cluster_sign_flip_p"], 1.0)

    def test_incomplete_unbalanced_and_forged_timings_are_rejected(self):
        for mutation in ("missing", "unbalanced", "forged_mean"):
            result = copy.deepcopy(self.meta["benchmark-results"])
            if mutation == "missing":
                result["rows"].pop()
            elif mutation == "unbalanced":
                result["rows"][0]["position"] = result["rows"][1]["position"]
            else:
                result["mean_ms"]["bi_encoder"] += 100
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                check_benchmark(self.meta["benchmark-plan"], result)

    def test_fixture_byte_changes_are_detected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            save(root / "checksums.json", read(FIXTURE / "checksums.json"))
            (root / "records.jsonl").write_text("{}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_fixture(root)

    def test_existing_experiments_are_not_overwritten(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            save(root / "manifest.json", {"existing": True})
            with self.assertRaisesRegex(ValueError, "empty output"):
                initialize(root)
            self.assertEqual(read(root / "manifest.json"), {"existing": True})

    def test_replay_cannot_be_converted_into_fresh_inference(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            initialize(root, replay=True)
            with self.assertRaisesRegex(ValueError, "Provenance changed"):
                initialize(root, fresh_judge=True)

    def test_cli_cannot_write_into_published_fixtures(self):
        with redirect_stderr(io.StringIO()):
            self.assertEqual(main(["replay", "--output", str(FIXTURE)]), 1)

    def test_cli_judge_returns_failure_when_labels_are_missing(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            initialize(root, fresh_judge=True)
            self.assertFalse((root / "judgments").exists())

            def failed_judge(root, run, client):
                save(root / "judge.json", self.meta["judge"])

            with (
                patch("nse.ablation.OllamaJudge", return_value=object()),
                patch("nse.ablation.judge", side_effect=failed_judge),
                redirect_stdout(io.StringIO()),
                redirect_stderr(io.StringIO()),
            ):
                self.assertEqual(main(["judge", "--output", str(root)]), 1)


if __name__ == "__main__":
    unittest.main()
