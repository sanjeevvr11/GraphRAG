# Phase 2 baseline: plain vector RAG

Results for the Phase 1 pipeline (`mode = vector`), measured with the Phase 2 harness.
This is the baseline every later phase is compared against.

- **Date run:** 2026-12-17, on Sanjeev's machine
- **Code:** commit `3e7775a` (phase 2: evaluation harness)
- **Retrieval:** `BAAI/bge-small-en-v1.5` embeddings, ChromaDB cosine search, top 5 passages
  given to the LLM (top 10 retrieved for Recall@10), 200-word chunks with 40-word overlap
- **LLM:** Groq `openai/gpt-oss-120b`, temperature 0, `reasoning_effort: low`
- **Questions:** first 50 of each dataset's 300 (HotpotQA dev distractor; MuSiQue-Ans dev,
  sampled 2/3/4 hops in rotation)
- **Source files:** `eval/results/baseline_hotpotqa_50.json` and `baseline_musique_50.json`
  (plus `_details.jsonl`). Every number below is copied from those runs' printed output.

> 50 questions is a small sample. One question moves EM by 2 points overall, and by about
> 6 points inside a single hop group. Treat this as a first look; the 300-question runs
> are the numbers to quote.

## Metrics used

| Metric | Meaning |
|---|---|
| EM | Exact Match: normalized answer equals the gold answer or an alias (lowercase, no punctuation, no a/an/the) |
| F1 | Token overlap between predicted and gold answer (partial credit) |
| recall@k | Share of gold supporting paragraphs among the top k retrieved passages |
| full_recall@5 | Share of questions where *all* gold paragraphs are in the top 5 (what the LLM sees) |
| IDK | Share of questions where the model answered "I don't know" |
| in_tok / out_tok | Average input / output tokens per question |
| avg_s / p95_s | Average / 95th-percentile seconds per question (retrieval + LLM) |

## Overall

| Dataset | n | EM | F1 | recall@2 | recall@5 | recall@10 | full_recall@5 | IDK | in_tok | out_tok | avg_s | p95_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HotpotQA | 50 | 0.540 | 0.605 | 0.740 | 0.850 | 0.950 | 0.700 | 0.260 | 776 | 84 | 6.465 | 8.436 |
| MuSiQue | 50 | 0.240 | 0.305 | 0.338 | 0.505 | 0.625 | 0.100 | 0.500 | 845 | 105 | 6.235 | 8.880 |

## By hop count

| Dataset | Hops | n | EM | F1 | recall@5 | full_recall@5 | IDK |
|---|---|---|---|---|---|---|---|
| HotpotQA | 2 | 50 | 0.540 | 0.605 | 0.850 | 0.700 | 0.260 |
| MuSiQue | 2 | 17 | 0.353 | 0.392 | 0.618 | 0.294 | 0.412 |
| MuSiQue | 3 | 17 | 0.294 | 0.398 | 0.529 | 0.000 | 0.353 |
| MuSiQue | 4 | 16 | 0.062 | 0.113 | 0.359 | 0.000 | 0.750 |

## By question type

| Dataset | Type | n | EM | F1 | recall@5 | full_recall@5 | IDK |
|---|---|---|---|---|---|---|---|
| HotpotQA | bridge | 36 | 0.417 | 0.483 | 0.792 | 0.583 | 0.361 |
| HotpotQA | comparison | 14 | 0.857 | 0.918 | 1.000 | 1.000 | 0.000 |
| MuSiQue | 2hop | 17 | 0.353 | 0.392 | 0.618 | 0.294 | 0.412 |
| MuSiQue | 3hop1 | 13 | 0.385 | 0.429 | 0.513 | 0.000 | 0.385 |
| MuSiQue | 3hop2 | 4 | 0.000 | 0.300 | 0.583 | 0.000 | 0.250 |
| MuSiQue | 4hop1 | 10 | 0.100 | 0.140 | 0.350 | 0.000 | 0.800 |
| MuSiQue | 4hop2 | 4 | 0.000 | 0.100 | 0.375 | 0.000 | 0.500 |
| MuSiQue | 4hop3 | 2 | 0.000 | 0.000 | 0.375 | 0.000 | 1.000 |

The MuSiQue sub-types with 2 to 4 questions are too small to interpret.

## Failure analysis

Every wrong answer (EM = 0, "I don't know" included) is labelled by comparing the gold
paragraphs with the 5 passages the LLM saw (`python -m eval.analyze_failures`).

| Dataset | Wrong | retrieval_miss | partial_retrieval | generation_error |
|---|---|---|---|---|
| HotpotQA | 23 of 50 | 0 (0%) | 13 (57%) | 10 (43%) |
| MuSiQue | 38 of 50 | 1 (3%) | 36 (95%) | 1 (3%) |

(The seeded 20-question samples: HotpotQA 0 / 13 / 7, MuSiQue 1 / 18 / 1.)

## What the numbers say

1. **Accuracy drops as hops increase.** MuSiQue EM goes 0.353 → 0.294 → 0.062 for 2 → 3 → 4
   hops, and the model abstains on 75% of 4-hop questions.
2. **Retrieval is the bottleneck on multi-hop questions.** Full recall@5 is 0.294 at 2 hops
   and 0 at 3 and 4 hops: vector search never retrieved every needed paragraph. 95% of
   MuSiQue errors are `partial_retrieval`. The first hop (the entity named in the question)
   is usually found; the later hops, about entities the question never names, are not.
   This is the gap the knowledge graph (Phases 4–5) is meant to close, and full_recall@5
   is the number it should raise.
3. **HotpotQA bridge questions show the same pattern.** Comparison questions name both
   entities, so retrieval finds both paragraphs (full recall 1.0, EM 0.857). Bridge
   questions hide the second entity (EM 0.417, IDK 36%).
4. **Many missing paragraphs are just outside the top 5.** HotpotQA recall@10 is 0.95 vs
   recall@5 0.85, so re-ranking (Phase 3) should help without a graph.
5. **EM understates accuracy somewhat.** Several `generation_error` cases are correct
   answers in a different form: "Robert Erskine Childers" vs gold "Robert Erskine Childers
   DSC", "Ethiopian sovereignty" vs "sovereignty", "10" vs "ten". All modes use the same
   scorer, so comparisons between modes stay fair. A few are real model mistakes, such as
   answering "Yes" to a question that asks for a name.
6. **Cost:** about 900 tokens and 6.3 seconds per question, almost all of it the LLM call.
   300 questions per dataset is roughly 540K tokens, close to 3 days of Groq's base
   200K-tokens-per-day limit for this model.

## Reproduce

```bash
python -m eval.run_eval --dataset hotpotqa --mode vector --n 50 --name baseline_hotpotqa_50
python -m eval.run_eval --dataset musique  --mode vector --n 50 --name baseline_musique_50
python -m eval.compare eval/results/baseline_hotpotqa_50.json eval/results/baseline_musique_50.json
python -m eval.analyze_failures eval/results/baseline_musique_50_details.jsonl
```

Answers come from the disk cache on re-runs, so scores are identical; only the latency
columns can change slightly, because retrieval time is measured live.
