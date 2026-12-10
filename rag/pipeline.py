"""Plain RAG: retrieve the top-k chunks, ask the LLM to answer only from them, with citations.

CLI: python -m rag.pipeline "your question"
"""
import sys
from functools import lru_cache

import chromadb
from sentence_transformers import SentenceTransformer

from rag.llm import generate
from settings import load_config, path_from_root

PROMPT_TEMPLATE = """You are a question-answering assistant. Answer the question using ONLY the context below.

Rules:
- Every factual claim must cite its source as [title], using the exact title shown in the context.
- If the context does not contain the answer, reply exactly: I don't know
- Be concise: answer in one to three sentences.

Context:
{context}

Question: {question}
Answer:"""


@lru_cache(maxsize=1)
def _embedder() -> SentenceTransformer:
    return SentenceTransformer(load_config()["embedding"]["model"])


@lru_cache(maxsize=1)
def _collection():
    cfg = load_config()["vector_db"]
    client = chromadb.PersistentClient(path=str(path_from_root(cfg["path"])))
    return client.get_collection(cfg["collection"])


def retrieve(question: str, top_k: int | None = None) -> list[dict]:
    cfg = load_config()
    top_k = top_k or cfg["retrieval"]["top_k"]
    query = cfg["embedding"]["query_instruction"] + question
    embedding = _embedder().encode([query], normalize_embeddings=True).tolist()
    res = _collection().query(query_embeddings=embedding, n_results=top_k)
    return [
        {
            "title": meta["title"],
            "paragraph_id": meta["paragraph_id"],
            "text": doc,
            "score": 1 - dist,  # cosine similarity
        }
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
    ]


def build_prompt(question: str, chunks: list[dict]) -> str:
    context = "\n\n".join(f"[{c['title']}]\n{c['text']}" for c in chunks)
    return PROMPT_TEMPLATE.format(context=context, question=question)


def ask(question: str) -> dict:
    chunks = retrieve(question)
    answer = generate(build_prompt(question, chunks))
    return {"question": question, "answer": answer, "sources": chunks}


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit('Usage: python -m rag.pipeline "your question"')
    result = ask(" ".join(sys.argv[1:]))
    print(f"\nAnswer:\n{result['answer']}\n\nSources:")
    for i, s in enumerate(result["sources"], 1):
        print(f"  {i}. [{s['title']}] ({s['paragraph_id']}, score={s['score']:.3f})")


if __name__ == "__main__":
    main()
