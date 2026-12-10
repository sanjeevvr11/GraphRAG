# graphrag-engine

A generic GraphRAG system, built step by step. Currently: Phase 0 (setup) and Phase 1 (plain RAG baseline).

## Setup (Python 3.11)

```bash
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # then put your GROQ_API_KEY in .env
```

## Run

```bash
python -m eval.download_data       # HotpotQA dev (distractor) from Hugging Face, first 300 questions -> data/corpus/
python -m ingest.build_index       # chunk + embed (bge-small-en-v1.5) -> ChromaDB at data/chroma_db/
python -m rag.pipeline "Which magazine was started first, Arthur's Magazine or First for Women?"
```

## Layout

| Path | Purpose |
|---|---|
| `config.yaml` | All settings: data paths, vector DB path, embedding model, chunking, top-k, LLM model |
| `settings.py` | Loads `config.yaml` and resolves paths from the repo root |
| `eval/download_data.py` | Downloads HotpotQA and writes `questions.json` + `paragraphs.json` |
| `ingest/build_index.py` | Chunks paragraphs, embeds them, stores them in ChromaDB with title + paragraph id |
| `rag/llm.py` | `generate(prompt)` via Groq |
| `rag/pipeline.py` | `ask(question)`: retrieve top 5, cited answer or "I don't know", plus the CLI |
