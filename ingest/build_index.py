"""Chunk a dataset's corpus, embed it with bge-small, and store it in ChromaDB.

Run: python -m ingest.build_index --dataset hotpotqa   (or musique)
Each dataset has its own collection (names in config.yaml). The collection is rebuilt
from scratch each time, so it is safe to re-run.
"""
import argparse

import chromadb

from eval.data_io import load_corpus
from settings import DATASETS, load_config, path_from_root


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
                "id": f"{p['doc_id']}_c{i}",
                "text": piece,
                "metadata": {
                    "title": p["title"],
                    "doc_id": p["doc_id"],
                    "chunk_index": i,
                },
            })
    return chunks


def get_collection(cfg: dict, dataset: str, reset: bool = False):
    client = chromadb.PersistentClient(path=str(path_from_root(cfg["vector_db"]["path"])))
    name = cfg["vector_db"]["collections"][dataset]
    if reset and name in [c.name for c in client.list_collections()]:
        client.delete_collection(name)
    # cosine distance matches the normalized bge embeddings
    return client.get_or_create_collection(name, metadata={"hnsw:space": "cosine"})


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the vector index for one dataset")
    parser.add_argument("--dataset", default=load_config()["eval"]["default_dataset"], choices=DATASETS)
    args = parser.parse_args()

    cfg = load_config()
    paragraphs = load_corpus(args.dataset)

    chunks = make_chunks(
        paragraphs,
        cfg["chunking"]["chunk_size_words"],
        cfg["chunking"]["overlap_words"],
    )
    print(f"{len(paragraphs)} paragraphs -> {len(chunks)} chunks")

    from sentence_transformers import SentenceTransformer  # heavy import, only when indexing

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

    collection = get_collection(cfg, args.dataset, reset=True)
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
