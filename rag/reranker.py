"""Cross-encoder re-ranking: rescore candidate chunks by reading question and passage together.

A bi-encoder (bge-small) embeds question and passage separately, so it cannot compare their
words directly. A cross-encoder feeds "question [SEP] passage" through one transformer and
outputs a relevance score: more accurate, but one model pass per pair, so we only apply it
to a small pool of candidates from hybrid retrieval.
"""
from functools import lru_cache

from settings import load_config


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import CrossEncoder  # heavy import, loaded on first use

    return CrossEncoder(load_config()["retrieval"]["rerank"]["model"])


def rerank(question: str, chunks: list[dict], k: int, score_fn=None) -> list[dict]:
    """Return the top-k chunks ordered by cross-encoder score (kept in `score`).

    The previous score is kept as `pre_rerank_score`. score_fn(pairs) -> scores can be
    passed in tests instead of the real model.
    """
    if not chunks:
        return []
    pairs = [(question, f"{c['title']}: {c['text']}") for c in chunks]
    if score_fn is None:
        batch_size = load_config()["retrieval"]["rerank"].get("batch_size", 32)
        scores = _model().predict(pairs, batch_size=batch_size, show_progress_bar=False)
    else:
        scores = score_fn(pairs)
    order = sorted(range(len(chunks)), key=lambda i: -float(scores[i]))
    return [{**chunks[i], "pre_rerank_score": chunks[i].get("score"), "score": float(scores[i])}
            for i in order[:k]]
