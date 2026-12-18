# Phase 3 results: BM25, hybrid search and cross-encoder re-ranking

Phase 3 adds three retrieval modes next to the Phase 2 baseline (`vector`) and compares
how well each one finds the gold supporting paragraphs. This page covers **retrieval only**
(`--retrieval-only`, no LLM calls). Answer quality (EM/F1) for the best mode is still to run.

- **Date run:** 2026-12-18, on Sanjeev's machine
- **Code:** commit `bbfb145` (phase 3: BM25, hybrid (RRF) and cross-encoder rerank retrieval modes)
- **Questions:** the same first 50 per dataset as the [Phase 2 baseline](phase2_baseline.md)
- **Source:** printed output of `eval.run_eval --retrieval-only` for each dataset and mode
  (`eval/results/<dataset>_<mode>_retrieval.json`)

| Mode | How chunks are found |
|---|---|
| `vector` | bge-small-en-v1.5 embeddings, cosine similarity in Chroma (baseline) |
| `bm25` | Okapi BM25 keyword scores (k1 = 1.5, b = 0.75), title + text indexed, stopwords removed |
| `hybrid` | top 30 from BM25 and top 30 from vector, merged with Reciprocal Rank Fusion (k = 60) |
| `hybrid_rerank` | the 30 best hybrid chunks re-scored by `cross-encoder/ms-marco-MiniLM-L-6-v2` |

> 50 questions per dataset is a small sample: one question moves recall@5 by about 1 to 2
> points overall, and more inside a hop group. Differences under ~3 points are noise.

## Overall

| Dataset | Mode | recall@2 | recall@5 | recall@10 | full_recall@5 | retrieval s/question |
|---|---|---|---|---|---|---|
| HotpotQA | vector | **0.740** | 0.850 | **0.950** | 0.700 | 0.275 |
| HotpotQA | bm25 | 0.510 | 0.730 | 0.900 | 0.480 | 0.004 |
| HotpotQA | hybrid | 0.640 | 0.850 | **0.950** | 0.700 | 0.264 |
| HotpotQA | hybrid_rerank | 0.700 | **0.860** | 0.930 | **0.720** | 0.551 |
| MuSiQue | vector | 0.338 | 0.505 | 0.625 | **0.100** | 0.196 |
| MuSiQue | bm25 | 0.295 | 0.405 | 0.487 | 0.020 | 0.005 |
| MuSiQue | hybrid | 0.350 | 0.445 | 0.587 | 0.040 | 0.215 |
| MuSiQue | hybrid_rerank | **0.393** | **0.542** | **0.645** | **0.100** | 0.423 |

The LLM sees the top 5 passages, so recall@5 and full_recall@5 are the columns that matter
most for answer quality.

## MuSiQue by hop count (recall@5 / full_recall@5)

| Hops | n | vector | bm25 | hybrid | hybrid_rerank |
|---|---|---|---|---|---|
| 2 | 17 | 0.618 / 0.294 | 0.471 / 0.059 | 0.529 / 0.118 | 0.618 / 0.294 |
| 3 | 17 | 0.529 / 0.000 | 0.412 / 0.000 | 0.471 / 0.000 | 0.549 / 0.000 |
| 4 | 16 | 0.359 / 0.000 | 0.328 / 0.000 | 0.328 / 0.000 | **0.453** / 0.000 |

## HotpotQA by question type (recall@5 / full_recall@5)

| Type | n | vector | bm25 | hybrid | hybrid_rerank |
|---|---|---|---|---|---|
| bridge | 36 | 0.792 / 0.583 | 0.708 / 0.417 | 0.806 / 0.611 | 0.806 / 0.611 |
| comparison | 14 | 1.000 / 1.000 | 0.786 / 0.643 | 0.964 / 0.929 | 1.000 / 1.000 |

## What the numbers say

1. **BM25 alone is the weakest mode on both datasets.** It is about 70 times faster, but
   MuSiQue questions are paraphrased, so the question's words often aren't in the paragraph.
2. **Plain hybrid (equal-weight RRF) does not beat vector.** It ties on HotpotQA recall@5
   and drops on MuSiQue (0.505 → 0.445). RRF gives both lists the same weight, so the weaker
   BM25 list pushes good vector results down. Hybrid helps when the two retrievers are
   about equally good, and here they aren't.
3. **The cross-encoder recovers that loss and adds a modest gain.** It's the best mode on
   MuSiQue (recall@5 0.505 → 0.542, recall@10 0.625 → 0.645). Most of the gain is on 4-hop
   questions (0.359 → 0.453). On HotpotQA it's within noise of vector (0.850 → 0.860),
   with slightly lower recall@2 and recall@10.
4. **Full recall on multi-hop questions doesn't move.** MuSiQue full_recall@5 stays at 0.10,
   and at 0 for 3 and 4 hops in every mode. Better ranking can't surface a paragraph about
   an entity the question never names. This supports the Phase 2 conclusion that the
   knowledge graph (Phases 4–5) is what multi-hop retrieval needs.
5. **Cost:** re-ranking roughly doubles retrieval time (about 0.4 to 0.55 s per question on
   CPU). That is still small next to the ~6 s LLM call, and it uses no extra LLM tokens.

## Answer quality (to run)

Full runs with the LLM for `hybrid_rerank`, about 45K Groq tokens per dataset:

```bash
python -m eval.run_eval --dataset hotpotqa --mode hybrid_rerank --n 50 --name hybrid_rerank_hotpotqa_50
python -m eval.run_eval --dataset musique  --mode hybrid_rerank --n 50 --name hybrid_rerank_musique_50
python -m eval.compare eval/results/baseline_hotpotqa_50.json eval/results/hybrid_rerank_hotpotqa_50.json \
                       eval/results/baseline_musique_50.json eval/results/hybrid_rerank_musique_50.json
```

## Reproduce the retrieval tables

```bash
for d in hotpotqa musique; do for m in vector bm25 hybrid hybrid_rerank; do
  python -m eval.run_eval --dataset $d --mode $m --n 50 --retrieval-only; done; done
python -m eval.compare
```
