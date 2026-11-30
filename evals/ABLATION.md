# Reproduce the 100-query ablation

[Findings and interpretation](results/2026-11-30-ablation/README.md) ·
[Runner](../ablation.py) · [Implementation](../nse/ablation.py)

The study compares provider order, bi-encoder-only ranking, the production
bi-encoder → cross-encoder cascade, and a direct cross-encoder on identical
candidate pools. All methods return five results from at most 20 candidates;
the cascade shortlists ten. This experiment does not change serving behavior.

## 1. Replay the published analysis

From the repository root, with uv and the project's Python 3.11 environment:

```powershell
uv sync --locked
uv run --locked ablation.py replay
```

The first dependency installation needs internet access. After installation,
replay requires **no API key, live web requests, Ollama server, or model weights**.
It expands the committed fixture into `.cache/nse/evals/ablation-replay/`,
recalculates all metrics and 100,000 paired cluster resamples per comparison,
recomputes the saved secondary-label agreement and timing statistics, and
compares the report with the published reference. It is analysis of saved
measurements, not fresh model inference.

Successful output includes:

```text
status: complete
completed_queries: 100
candidate_judgments: 1951
independently_recomputed_metric_values: 800
unchanged_original_rankings: 90
verified_balanced_timing_runs: 90
```

Inspect `report.json`, `judge-agreement.json`, `benchmark-results.json`, and
`integrity-audit.json` in that output directory. `report.json` includes per-query
scores, original/new cohorts, category summaries, paired intervals, sign-flip
p-values, and Holm-adjusted secondary p-values. A fresh blind `human-review.json`
packet is generated with unfilled grades; existing human annotations survive
report regeneration. No human labels were supplied for the published study.

## 2. Rerun the trained models locally

Download the project's pinned checkpoints once if needed. This can transfer
roughly 0.9 GB; it does not retrain anything. Checkpoint discovery and loading are
the same as the production service.

```powershell
uv run python -m nse download-models
uv run --locked ablation.py init --output .cache/nse/evals/ablation-rerun
uv run --locked ablation.py rank --output .cache/nse/evals/ablation-rerun
uv run --locked ablation.py report --output .cache/nse/evals/ablation-rerun
uv run --locked ablation.py verify --output .cache/nse/evals/ablation-rerun
```

`init` copies frozen snippets and matching cached relevance labels, **not saved
rankings**. `rank` runs the production cascade and direct cross-encoder on CPU,
records new scores and timings, and rejects checkpoint hashes that differ from
the published study. Use `--models-dir PATH` if your checkpoints live elsewhere.
This isolates ranking behavior while holding the query pools and labels fixed.
Fresh scores may differ slightly across hardware or library versions; provenance
is recorded, and the reference report is never overwritten.

## 3. Repeat the CPU benchmark

After ranking, stop other local inference workloads, including the judge. The
runner does not stop other applications for you.

```powershell
uv run --locked ablation.py benchmark --output .cache/nse/evals/ablation-rerun
uv run --locked ablation.py verify --output .cache/nse/evals/ablation-rerun
```

One seeded query per category gives ten questions. Each of three methods runs
three times, with method position balanced within each question. Both models
are warmed before timing; each timed ordering must match its saved ranking.
Elapsed times include tokenization, inference, and sorting. Model startup,
provider requests, and answer generation are excluded. CPU/thread settings and
library versions are retained in `ranker.json`. Expect different timings on
different PCs. A completed benchmark is reused, not overwritten; use a new run
directory to obtain another independent set of timings.

## 4. Rerun the local judge (optional)

Use a **new** output directory to avoid mixing fresh and historical labels.
Start Ollama locally and install `qwen3:4b` if necessary (`ollama pull qwen3:4b`).
Then run:

```powershell
uv run --locked ablation.py init --fresh-judge --output .cache/nse/evals/ablation-rejudge
uv run --locked ablation.py rank --output .cache/nse/evals/ablation-rejudge
uv run --locked ablation.py judge --output .cache/nse/evals/ablation-rejudge
uv run --locked ablation.py report --output .cache/nse/evals/ablation-rejudge
uv run --locked ablation.py verify --output .cache/nse/evals/ablation-rejudge
```

This makes 1,951 local judging requests and can take substantial time. The judge
uses temperature 0, seed 42, context 8,192, output budget 256, `think: false`,
and the original structured relevance rubric. The prompt contains query and
snippet only; method, scores, URL, and provider rank are hidden. The saved judge
digest is `359d7dd4bcdab3d86b87d73ac27966f4dbb9f5efdfcc75d34a8764a09474fae7`.
Ollama tags can resolve to other weights later; compare `judge.json` digests when
claiming the same judge. Even matching settings do not guarantee identical new
labels across runtimes.

The default URL is `http://localhost:11434`; override with
`--ollama-url http://127.0.0.1:11435` if using a separate local server. The
published run used port 11435 with Ollama 0.17.1. The secondary Codex review has
no pinned hosted checkpoint, so only its **saved-label agreement calculation**
is reproducible. It is not regenerated or silently reused as human ground truth.

## Integrity and artifacts

The compact archive in [fixtures/ablation-100](fixtures/ablation-100) contains:

| File | Contents |
| --- | --- |
| `records.jsonl` | 100 records: query, full frozen snapshot, four rankings and scores, 1,951 primary judgments with raw responses; original three-way orders for the historical cohort |
| `metadata.json` | Frozen manifest and protocol, checkpoint/source hashes, judge digest/prompt/options, raw 90-run timing benchmark, secondary-review protocol, blinded sample and labels |
| `queries.json` | Standalone 100-question set with categories, cohorts, and prespecified topic families |
| `checksums.json` | SHA-256 hashes of the three archive files; Git attributes preserve LF line endings |

Source URLs and captured excerpts retain their original provenance. The archive
contains no API credentials, account-usage records, or local deployment state.
Generated run directories remain ignored by Git. Snapshot fingerprints link
rankings and labels to the exact inputs. Changed provenance, malformed grades,
non-finite scores, truncated judge responses, and unbalanced timing runs fail
verification. Missing labels are reported as incomplete coverage, never grade 0.

Runs use an exclusive `.running` lock. Resume by repeating the same command;
successful records are reused. If a process crashes, inspect the PID in the lock
and remove the lock only after confirming that process is no longer running.
Do not run the original three-way `eval.py` against a four-way output directory.

Fresh web capture is a **different experiment**: provider results change over
time and consume API credits. The existing `eval.py --stage capture` supports a
new `--output` and `--queries evals/fixtures/ablation-100/queries.json`; it must not
overwrite these frozen snapshots. Live capture is unnecessary for every command
above, and the four-way runner deliberately makes no search requests.

Regression tests:

```powershell
uv run --locked python -m unittest discover -s tests -p "test_ablation.py"
```
