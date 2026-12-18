# graphrag-engine

A generic GraphRAG system for multi-hop question answering, built step by step.
Currently: Phase 0 (setup), Phase 1 (plain RAG baseline), Phase 2 (evaluation harness) and
Phase 3 (BM25, hybrid search and cross-encoder re-ranking).

## Setup (Python 3.11)

```bash
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # then put your GROQ_API_KEY in .env
```

## Data and index

```bash
python -m eval.download_data                    # HotpotQA dev (distractor), first 300 questions
python -m eval.download_musique                 # MuSiQue-Ans dev, 100 questions each at 2/3/4 hops
python -m ingest.build_index --dataset hotpotqa # chunk + embed (bge-small) -> Chroma collection per dataset
python -m ingest.build_index --dataset musique
```

Both datasets are normalized to `data/processed/<dataset>/questions.jsonl`
(`id, question, answer, answer_aliases, type, num_hops, supporting_titles, supporting_doc_ids`)
and `corpus.jsonl` (`doc_id, title, text`).

## Ask a question

```bash
python -m rag.pipeline "Which magazine was started first, Arthur's Magazine or First for Women?"
python -m rag.pipeline --dataset musique --mode vector "your question"
python -m rag.pipeline --dataset musique --mode hybrid_rerank "your question"
```

Retrieval modes (`--mode`):

| Mode | How chunks are found |
|---|---|
| `vector` | bge-small embeddings, cosine similarity in Chroma |
| `bm25` | Okapi BM25 keyword scores over the same chunks (index built in memory on first use) |
| `hybrid` | top 30 from BM25 and top 30 from vector, merged with Reciprocal Rank Fusion |
| `hybrid_rerank` | the 30 best hybrid chunks re-scored by a cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) |

Pool sizes, the RRF constant, BM25 `k1`/`b` and the re-ranker model are under `retrieval` in `config.yaml`.

## Evaluate

```bash
python -m eval.run_eval --dataset hotpotqa --mode vector --n 50 --name baseline_hotpotqa_50
python -m eval.run_eval --dataset musique --mode hybrid --n 50 --retrieval-only   # Recall@k only, no LLM calls
python -m eval.compare                          # table of every run in eval/results/
python -m eval.analyze_failures eval/results/baseline_hotpotqa_50_details.jsonl
pytest                                          # unit tests (LLM is mocked)
```

`--retrieval-only` skips the LLM, so it uses no Groq quota and finishes in minutes; answer
metrics (EM, F1, IDK) show as `-`. Use it to compare retrieval modes before spending tokens.

Each run writes `eval/results/<name>.json` (metrics overall, by type and by hop count, config
snapshot, git commit, timestamp) and `<name>_details.jsonl` (one row per question).
Metrics: Exact Match and token F1 (SQuAD normalization, max over aliases), Recall@2/5/10 of
gold paragraphs, full recall@5 (all gold paragraphs retrieved), "I don't know" rate, average
tokens, average and p95 latency.

Every LLM call is cached on disk (`data/llm_cache/`, key = hash of model, settings and prompt),
so re-running an evaluation costs nothing and gives the same answers. Rate-limit (429) errors
are retried with exponential backoff, and every call is logged to `data/logs/llm_requests.jsonl`.

## Results

**At the end of Phase 3**: retrieval quality by mode, first 50 questions per dataset.
r@5 is the share of gold paragraphs in the 5 passages the LLM sees; full@5 is the share of
questions with every gold paragraph in those 5. Details:
[Phase 2 baseline](docs/results/phase2_baseline.md), [Phase 3 results](docs/results/phase3_hybrid_rerank.md).

| Mode | HotpotQA r@5 | HotpotQA full@5 | MuSiQue r@5 | MuSiQue 4-hop r@5 | MuSiQue full@5 |
|---|---|---|---|---|---|
| vector (baseline) | 0.850 | 0.700 | 0.505 | 0.359 | 0.100 |
| bm25 | 0.730 | 0.480 | 0.405 | 0.328 | 0.020 |
| hybrid (RRF) | 0.850 | 0.700 | 0.445 | 0.328 | 0.040 |
| hybrid + rerank | **0.860** | **0.720** | **0.542** | **0.453** | 0.100 |

## Layout

| Path | Purpose |
|---|---|
| `config.yaml` | All settings: datasets, vector DB, embedding model, chunking, top-k, LLM, eval |
| `settings.py` | Loads `config.yaml` and resolves paths from the repo root |
| `eval/download_data.py` | Downloads HotpotQA and writes the shared dataset format |
| `eval/download_musique.py` | Downloads MuSiQue-Ans, samples by hop count, writes the shared format |
| `eval/data_io.py` | Reads and writes `questions.jsonl` / `corpus.jsonl` |
| `ingest/build_index.py` | Chunks a dataset's corpus, embeds it, stores it in its Chroma collection |
| `rag/llm.py` | Groq calls with disk cache, 429 backoff and a token/latency log |
| `rag/pipeline.py` | `ask(question, mode, dataset)`: retrieve, short cited answer or "I don't know" |
| `rag/bm25.py` | Okapi BM25 keyword index over a dataset's Chroma chunks |
| `rag/fusion.py` | Reciprocal Rank Fusion of several ranked lists |
| `rag/reranker.py` | Cross-encoder re-ranking of candidate chunks |
| `eval/metrics.py` | EM, F1, Recall@k, full recall, aggregation by group |
| `eval/run_eval.py` | Runs a mode on a dataset and saves results |
| `eval/compare.py` | Compares saved runs in a table |
| `eval/analyze_failures.py` | Labels wrong answers as retrieval miss, partial retrieval or generation error |
| `tests/` | pytest tests for the pure logic |
