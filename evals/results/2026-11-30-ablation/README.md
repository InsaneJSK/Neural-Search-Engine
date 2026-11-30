# 100-query retrieval ablation — November 30, 2026

**The cross-encoder improves on bi-encoder-only ranking; this evaluation does
not establish a win over Tavily.** A separate repeated CPU benchmark supports
testing a simpler, direct cross-encoder path for small web-candidate pools.

All **100 curated English questions**, across **10 categories** and **96 topic
families**, completed with **1,951 frozen candidate snippets**. Four methods used
identical candidate pools and unchanged trained checkpoints. No retraining or
production pipeline changes were made for this experiment.

[Exact report](report.json) · [Reproduce the analysis](../../ABLATION.md) ·
[Frozen records and provenance](../../fixtures/ablation-100) ·
[Original 30-query results](../2026-09-21-tavily.md)

## Ranking quality

| Method | nDCG@5, all 100 | Precision@5, all 100 | nDCG@5, original 30 | nDCG@5, new 70 |
| --- | ---: | ---: | ---: | ---: |
| Tavily order | 0.8736 | 0.9600 | 0.8788 | 0.8714 |
| Bi-encoder only | 0.7788 | 0.9040 | 0.7153 | 0.8060 |
| Bi-encoder → cross-encoder | 0.8519 | 0.9600 | 0.8711 | 0.8437 |
| Direct cross-encoder | 0.8589 | 0.9640 | 0.8580 | 0.8593 |

The production cascade scores all candidates with the bi-encoder, retains ten,
then returns the cross-encoder's top five. Direct cross-ranking scores all
candidates with the same cross-encoder, bypassing the dense shortlist. Provider
order and bi-encoder-only ranking also return five. nDCG uses exponential gains
`2^grade - 1` and an ideal ordering of the **entire** frozen candidate pool;
Precision@5 counts grades ≥2 and uses denominator five.

| Comparison on all 100 (first minus second) | nDCG@5 difference | 95% cluster-bootstrap CI | Wins / ties / losses | Holm-adjusted sign-flip p |
| --- | ---: | --- | --- | ---: |
| Cascade minus bi-encoder | +0.0731 | [+0.0413, +0.1068] | 50 / 30 / 20 | 0.00040 |
| Cascade minus Tavily | −0.0217 | [−0.0472, +0.0037] | 27 / 34 / 39 | 0.59927 |
| Direct cross minus cascade | +0.0070 | [−0.0062, +0.0208] | 26 / 57 / 17 | 1.00000 |

The strongest observed quality result is the cross-encoder stage's improvement
over the dense ranking. Tavily still has the highest mean nDCG. Its comparison
with the cascade is inconclusive at this sample size; an interval crossing zero
does not establish equivalence.

The **prespecified primary comparison** was direct cross minus cascade on the
**70 new questions**: delta **+0.0156**, 95% bootstrap CI **[+0.0007, +0.0319]**,
paired cluster sign-flip **p=0.0539** (Holm-adjusted secondary family p=0.4853).
The bootstrap interval narrowly excludes zero while the sign-flip test does not
cross 0.05. Treat this as **borderline evidence**, not robust superiority.
Direct cross performed worse than the cascade on the original 30-query mean.

The query set, topic families, and primary comparison were frozen before the
new capture and scoring. The original 30 snapshots and 551 grades were reused;
the other 70 supplied 1,400 new labels. Cohorts are reported separately because
the original and new snippets were captured on different dates. Changes in the
combined metric relative to the earlier report reflect a larger query mix,
not an improvement produced by retraining.

Uncertainty uses **100,000 paired cluster-bootstrap draws** over prespecified
topic families, with seed 20261130 and deterministic per-comparison offsets.
Cluster sign-flips test paired differences. JSON includes all pair/metric tests
and Holm adjustment over 12 comparisons within each cohort/combined summary.
The displayed confidence intervals are not multiplicity-adjusted. All intervals
condition on the saved Qwen labels and do not account for label error.

## Repeated CPU benchmark

The benchmark sampled **one seeded question per category**, then ran **three
methods × three repeats × ten questions = 90 timed runs**. Each method occupied
each timing position once per question. Both models were warmed, and local
judge inference had finished before measurement.

| Method | Mean ranking time |
| --- | ---: |
| Bi-encoder only | 2.566 s |
| Cascade | 3.820 s |
| Direct cross-encoder | 2.695 s |

Direct cross-ranking used **29.4% less ranking time** than the cascade and was
faster on all ten sampled questions. The mean paired difference between
per-query medians was **−1.141 s**, with a 95% paired-query bootstrap interval
of **[−1.304, −0.968] s**.

Timings include tokenization, inference, and sorting, and exclude model loading,
web fetching, HTTP/MCP overhead, and answer generation. They are exploratory
measurements on one CPU system using eight Torch threads, Python 3.11.9,
Torch 2.14.0+cpu, and Transformers 4.57.6; they are not end-to-end demo timings or
service guarantees. The bi-encoder re-encodes fresh web snippets on every query,
so this result does not generalize to a pre-indexed dense retrieval corpus.
The full 100-query single-pass stage timings remain in each saved record;
the repeated benchmark is the basis of the 29.4% figure.

The shortlist's **oracle** mean nDCG@5 is 0.9657: even perfect sorting within the
dense top ten cannot recover ideal top-five gain on 24/100 questions. This is a
label-derived ceiling, not achieved model performance. Dropping a relevant
candidate alone does not necessarily hurt top-five quality.

## Label quality and limits

The primary judge was local **Qwen3:4b**, with a pinned digest, Ollama 0.17.1,
temperature 0, seed 42, context 8,192, output budget 256, and thinking disabled.
It graded query–snippet relevance from 0 to 3 without seeing URLs, method labels,
scores, or rank positions. All 1,951 accepted responses completed normally,
matched the structured schema, and retain raw responses for inspection.

A second **model-based** review sampled one candidate per question and hid
Qwen's grades and ranking information until all 100 secondary grades were
recorded. The reviewer was the Codex assistant; its exact hosted checkpoint was
unavailable. Agreement was:

- **65%** exact ordinal agreement; **95%** within one grade.
- **91%** agreement on relevant/not relevant (grade ≥2).
- Quadratic weighted κ **0.590**.

Agreement does not establish correctness. The sample covers only 100 of 1,951
labels, the hosted review cannot be rerun as a pinned inference job, and there
are **zero human ground-truth labels**. Saved labels, reasons, and the blinded
sample are included; `ablation.py replay` regenerates the full comparison.

This is a curated English question set from one provider, not representative
user traffic or a public held-out benchmark. It measures snippet relevance,
not full-page relevance, factual answer accuracy, or citation entailment. No
matched pretrained-model baseline was evaluated, so these ablations do not
isolate the causal benefit of fine-tuning. The production architecture was not
changed based on a small experimental difference.

## Verification

The portable replay independently recalculates **800 per-query metric values**,
checks **1,951 judgments**, compares all aggregate/cohort statistics with the
reference, verifies **90 unchanged original rankings**, and checks the balance
and statistics of all **90 timed runs**. Raw pools, scores, model hashes, judge
provenance, source-code hashes, and the experimental protocol are committed.

```powershell
uv run --locked ablation.py replay
```

No provider or LLM API calls are made during replay. Fresh CPU ranking, timing,
and optional local rejudging have separate commands in the
[reproduction guide](../../ABLATION.md). Runtime versions and file hashes are
recorded so differences can be investigated rather than silently overwritten.

Publication checks passed: **67 Python tests**, including **12 ablation regression
tests**; full offline statistical replay; and a real-checkpoint smoke test that
reproduced all four frozen rankings for `q01`. The smoke test validates the
ported inference path; it is not an additional 100-query model rerun.
