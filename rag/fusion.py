"""Reciprocal Rank Fusion (RRF): merge several ranked lists into one.

Each chunk gets sum over lists of 1 / (rrf_k + rank), with rank starting at 1. Only the rank
matters, not the raw score, which is why it suits BM25 (unbounded scores) plus cosine
similarity (0 to 1). rrf_k = 60 is the value from the original paper (Cormack et al., 2009);
larger values flatten the gap between first and tenth place.
"""


def chunk_key(chunk: dict) -> str:
    """Identity of a chunk across retrievers (doc id plus text, since a doc can have several chunks)."""
    return chunk.get("chunk_id") or f"{chunk['doc_id']}::{chunk['text'][:200]}"


def reciprocal_rank_fusion(rankings: list[list[dict]], rrf_k: int = 60, k: int | None = None) -> list[dict]:
    """Fuse ranked chunk lists; returns chunks best first with `score` = RRF score."""
    scores: dict[str, float] = {}
    first_seen: dict[str, dict] = {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, start=1):
            key = chunk_key(chunk)
            scores[key] = scores.get(key, 0.0) + 1.0 / (rrf_k + rank)
            first_seen.setdefault(key, chunk)
    order = sorted(scores, key=lambda key: -scores[key])  # sorted() is stable: ties keep first-seen order
    fused = [{**first_seen[key], "score": round(scores[key], 6)} for key in order]
    return fused[:k] if k else fused
