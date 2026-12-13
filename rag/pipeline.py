"""RAG pipeline: retrieve passages for a question, then ask the LLM to answer from them, with citations.

ask(question, mode, dataset) is the single entry point. Phase 2 implements mode "vector"
(plain dense retrieval from Phase 1); later phases add the other modes listed in MODES.

CLI: python -m rag.pipeline "your question" [--dataset hotpotqa] [--mode vector]
"""
import argparse
import re
import time
from functools import lru_cache

import chromadb

from rag.llm import generate_with_usage
from settings import DATASETS, load_config, path_from_root

MODES = ("vector", "bm25", "hybrid", "hybrid_rerank", "graph", "hybrid_graph", "routed")
IMPLEMENTED_MODES = ("vector",)

ABSTAIN = "I don't know"

PROMPT_TEMPLATE = """You are a question-answering assistant. Answer the question using ONLY the context below.

Reply in exactly this format:
Answer: <the shortest possible answer: a name, date, number, yes/no or short phrase; no full sentence, no citation>
Explanation: <one or two sentences; cite every fact as [title], using the exact title shown in the context>

If the context does not contain the answer, reply exactly:
Answer: I don't know

Context:
{context}

Question: {question}
"""


@lru_cache(maxsize=1)
def _embedder():
    from sentence_transformers import SentenceTransformer  # heavy import, loaded on first query

    return SentenceTransformer(load_config()["embedding"]["model"])


@lru_cache(maxsize=None)
def _collection(dataset: str):
    cfg = load_config()["vector_db"]
    client = chromadb.PersistentClient(path=str(path_from_root(cfg["path"])))
    try:
        return client.get_collection(cfg["collections"][dataset])
    except Exception as err:  # chromadb raises different types across versions
        raise SystemExit(f"No index for {dataset!r}. Run: python -m ingest.build_index --dataset {dataset}") from err


def retrieve_vector(question: str, dataset: str, k: int) -> list[dict]:
    """Top-k chunks by cosine similarity of bge embeddings, best first."""
    query = load_config()["embedding"]["query_instruction"] + question
    embedding = _embedder().encode([query], normalize_embeddings=True).tolist()
    res = _collection(dataset).query(query_embeddings=embedding, n_results=k)
    return [
        {
            "title": meta["title"],
            "doc_id": meta["doc_id"],
            "text": doc,
            "score": 1 - dist,  # cosine similarity
        }
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
    ]


def retrieve(question: str, dataset: str, mode: str = "vector", k: int | None = None) -> list[dict]:
    """Ranked chunks for the question, using the retrieval method named by `mode`."""
    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode!r}. Choose from {MODES}.")
    if mode not in IMPLEMENTED_MODES:
        raise NotImplementedError(f"Mode {mode!r} is added in a later phase (see BUILD_PLAN.md).")
    return retrieve_vector(question, dataset, k or load_config()["retrieval"]["top_k"])


def build_prompt(question: str, chunks: list[dict]) -> str:
    context = "\n\n".join(f"[{c['title']}]\n{c['text']}" for c in chunks)
    return PROMPT_TEMPLATE.format(context=context, question=question)


def parse_answer(reply: str) -> str:
    """Pull the short answer out of the 'Answer: ...' line; strip citations like [Title]."""
    match = re.search(r"^\s*\**answer\**\s*:\s*(.*)$", reply, flags=re.IGNORECASE | re.MULTILINE)
    line = match.group(1) if match else (reply.strip().splitlines() or [""])[0]
    line = re.sub(r"\[[^\]]*\]", "", line)          # drop [citations]
    return line.strip().strip("*").strip().rstrip(".").strip()


def is_abstention(answer: str) -> bool:
    return re.search(r"\bi (?:don'?t|do not) know\b", answer.lower().replace("’", "'")) is not None


def ask(question: str, mode: str = "vector", dataset: str | None = None) -> dict:
    """Retrieve, prompt the LLM, and return the answer plus everything evaluation needs.

    `candidates` holds retrieval.candidate_k ranked chunks (used for Recall@k);
    the first retrieval.top_k of them are the `sources` shown to the LLM.
    """
    cfg = load_config()
    dataset = dataset or cfg["eval"]["default_dataset"]
    top_k = cfg["retrieval"]["top_k"]
    candidate_k = max(top_k, cfg["retrieval"].get("candidate_k", top_k))

    start = time.perf_counter()
    candidates = retrieve(question, dataset, mode, candidate_k)
    retrieval_s = time.perf_counter() - start

    sources = candidates[:top_k]
    llm = generate_with_usage(build_prompt(question, sources), mode=mode)
    short = parse_answer(llm["text"])
    return {
        "question": question,
        "mode": mode,
        "dataset": dataset,
        "answer": llm["text"],
        "short_answer": short,
        "abstained": is_abstention(short),
        "sources": sources,
        "candidates": candidates,
        "usage": {
            "model": llm["model"],
            "input_tokens": llm["input_tokens"],
            "output_tokens": llm["output_tokens"],
            "llm_latency_s": llm["latency_s"],
            "retrieval_latency_s": round(retrieval_s, 4),
            "cached": llm["cached"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask one question")
    parser.add_argument("question", nargs="+")
    parser.add_argument("--dataset", default=load_config()["eval"]["default_dataset"], choices=DATASETS)
    parser.add_argument("--mode", default="vector", choices=MODES)
    args = parser.parse_args()

    result = ask(" ".join(args.question), mode=args.mode, dataset=args.dataset)
    print(f"\n{result['answer']}\n\nSources:")
    for i, s in enumerate(result["sources"], 1):
        print(f"  {i}. [{s['title']}] ({s['doc_id']}, score={s['score']:.3f})")


if __name__ == "__main__":
    main()
