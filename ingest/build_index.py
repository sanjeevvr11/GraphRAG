"""Chunk the corpus paragraphs, embed them with bge-small, and store them in ChromaDB.

Run: python -m ingest.build_index
Rebuilds the collection from scratch each time, so it is safe to re-run.
"""
import json

import chromadb
from sentence_transformers import SentenceTransformer

from settings import load_config, path_from_root


def chunk_words(text: str, size: int, overlap: int) -> list[str]:
    """Split text into windows of `size` words that overlap by `overlap` words.

    Short paragraphs (most of HotpotQA) come back as a single chunk.
    """
    words = text.split()
    if len(words) <= size:
        return [text]
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return chunks


def make_chunks(paragraphs: list[dict], size: int, overlap: int) -> list[dict]:
    chunks = []
    for p in paragraphs:
        for i, piece in enumerate(chunk_words(p["text"], size, overlap)):
            chunks.append({
                "id": f"{p['paragraph_id']}_c{i}",
                "text": piece,
                "metadata": {
                    "title": p["title"],
                    "paragraph_id": p["paragraph_id"],
                    "chunk_index": i,
                },
            })
    return chunks


def get_collection(cfg: dict, reset: bool = False):
    client = chromadb.PersistentClient(path=str(path_from_root(cfg["vector_db"]["path"])))
    name = cfg["vector_db"]["collection"]
    if reset and name in [c.name for c in client.list_collections()]:
        client.delete_collection(name)
    # cosine distance matches the normalized bge embeddings
    return client.get_or_create_collection(name, metadata={"hnsw:space": "cosine"})


def main() -> None:
    cfg = load_config()
    corpus_file = path_from_root(cfg["data"]["corpus_dir"]) / "paragraphs.json"
    if not corpus_file.exists():
        raise SystemExit(f"{corpus_file} not found. Run: python -m eval.download_data")
    with open(corpus_file, encoding="utf-8") as f:
        paragraphs = json.load(f)

    chunks = make_chunks(
        paragraphs,
        cfg["chunking"]["chunk_size_words"],
        cfg["chunking"]["overlap_words"],
    )
    print(f"{len(paragraphs)} paragraphs -> {len(chunks)} chunks")

    model = SentenceTransformer(cfg["embedding"]["model"])
    # Passages are embedded as-is; only queries get the bge instruction prefix.
    # Title is prepended so the embedding knows which entity the text is about.
    texts_to_embed = [f"{c['metadata']['title']}: {c['text']}" for c in chunks]
    embeddings = model.encode(
        texts_to_embed,
        batch_size=cfg["embedding"]["batch_size"],
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    collection = get_collection(cfg, reset=True)
    batch = 1000  # stay under Chroma's max batch size
    for i in range(0, len(chunks), batch):
        part = chunks[i:i + batch]
        collection.add(
            ids=[c["id"] for c in part],
            documents=[c["text"] for c in part],
            metadatas=[c["metadata"] for c in part],
            embeddings=embeddings[i:i + batch].tolist(),
        )
    print(f"Stored {collection.count()} chunks in '{collection.name}' at {cfg['vector_db']['path']}")


if __name__ == "__main__":
    main()
