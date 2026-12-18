"""Okapi BM25 keyword retrieval, built in memory from the chunks already stored in Chroma.

BM25 scores a chunk for a query as the sum over query terms t of

    idf(t) * tf(t, d) * (k1 + 1) / (tf(t, d) + k1 * (1 - b + b * len(d) / avg_len))

  tf      how often t appears in the chunk (more is better, with diminishing returns set by k1)
  len(d)  chunk length in tokens; b controls how much long chunks are penalized
  idf(t)  log(1 + (N - df + 0.5) / (df + 0.5)): rare terms (names, dates) count more

It complements dense retrieval: exact names and numbers match even when the embedding
does not place them close to the question. Reading the chunks from Chroma keeps chunk ids
identical across retrievers, which fusion needs.
"""
import math
import re
from collections import Counter
from functools import lru_cache

import numpy as np

from settings import load_config

# Small English stopword list: words too common to help ranking.
STOPWORDS = frozenset("""
a an and are as at be been but by did do does for from had has have he her his how i in
into is it its of on or she that the their them they this to was were what when where which
who whom whose why will with you your
""".split())

_TOKEN = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens without stopwords. No stemming: names and numbers stay intact."""
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25Index:
    def __init__(self, chunks: list[dict], k1: float = 1.5, b: float = 0.75):
        """chunks: dicts with title, doc_id, text. The title is indexed with the text,
        like the embeddings, so a chunk about "Paris" matches the word Paris."""
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.term_freqs = [Counter(tokenize(f"{c['title']} {c['text']}")) for c in chunks]
        self.lengths = np.array([sum(tf.values()) for tf in self.term_freqs], dtype=float)
        self.avg_len = float(self.lengths.mean()) if len(chunks) else 0.0
        doc_freq = Counter(term for tf in self.term_freqs for term in tf)
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - df + 0.5) / (df + 0.5)) for t, df in doc_freq.items()}
        # inverted index: term -> [(chunk position, tf)], so a query only touches matching chunks
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for i, tf in enumerate(self.term_freqs):
            for term, count in tf.items():
                self.postings.setdefault(term, []).append((i, count))

    def scores(self, query: str) -> np.ndarray:
        """BM25 score of every chunk for the query (0 for chunks sharing no term)."""
        scores = np.zeros(len(self.chunks))
        norm = self.k1 * (1 - self.b + self.b * self.lengths / (self.avg_len or 1.0))
        for term in set(tokenize(query)):
            for i, tf in self.postings.get(term, ()):
                scores[i] += self.idf[term] * tf * (self.k1 + 1) / (tf + norm[i])
        return scores

    def search(self, query: str, k: int) -> list[dict]:
        """Top-k chunks with a positive score, best first."""
        scores = self.scores(query)
        top = np.argsort(-scores, kind="stable")[:k]
        return [{**self.chunks[i], "score": float(scores[i])} for i in top if scores[i] > 0]


@lru_cache(maxsize=None)
def get_index(dataset: str) -> BM25Index:
    """Build (once per process) the BM25 index over a dataset's Chroma collection."""
    from rag.pipeline import _collection  # same collection the vector mode searches

    data = _collection(dataset).get(include=["documents", "metadatas"])
    chunks = [
        {"title": meta["title"], "doc_id": meta["doc_id"], "text": doc, "chunk_id": cid}
        for cid, doc, meta in zip(data["ids"], data["documents"], data["metadatas"])
    ]
    chunks.sort(key=lambda c: c["chunk_id"])  # deterministic order, so ties break the same way
    cfg = load_config()["retrieval"]["bm25"]
    return BM25Index(chunks, k1=cfg["k1"], b=cfg["b"])
