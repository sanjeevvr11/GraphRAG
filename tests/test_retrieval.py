"""Phase 3 retrieval: BM25 scoring, Reciprocal Rank Fusion, re-ranking and the new pipeline modes.
No models or index needed: the vector retriever and the cross-encoder are faked."""
import math

import pytest

import rag.pipeline as pipeline
from rag.bm25 import BM25Index, tokenize
from rag.fusion import reciprocal_rank_fusion
from rag.reranker import rerank

CHUNKS = [
    {"title": "Paris", "doc_id": "p1", "chunk_id": "p1_c0", "text": "Paris is the capital of France."},
    {"title": "Lyon", "doc_id": "p2", "chunk_id": "p2_c0", "text": "Lyon is a city in France known for food."},
    {"title": "Berlin", "doc_id": "p3", "chunk_id": "p3_c0", "text": "Berlin is the capital of Germany."},
    {"title": "Eiffel Tower", "doc_id": "p4", "chunk_id": "p4_c0",
     "text": "The Eiffel Tower in Paris was completed in 1889 by Gustave Eiffel's company."},
]


def test_tokenize_drops_stopwords_keeps_numbers():
    assert tokenize("When was the Eiffel Tower completed, in 1889?") == ["eiffel", "tower", "completed", "1889"]


def test_bm25_ranks_exact_terms_first():
    index = BM25Index(CHUNKS)
    assert [c["doc_id"] for c in index.search("capital of Germany", 2)] == ["p3", "p1"]
    assert index.search("1889", 5)[0]["doc_id"] == "p4"
    assert index.search("Tokyo", 5) == []          # no shared term -> nothing returned


def test_bm25_score_matches_formula():
    index = BM25Index(CHUNKS, k1=1.5, b=0.75)
    # "germany" occurs once, only in p3; the indexed text is title + text
    n, df = len(CHUNKS), 1
    idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
    length = len(tokenize("Berlin Berlin is the capital of Germany."))
    norm = 1.5 * (1 - 0.75 + 0.75 * length / index.avg_len)
    expected = idf * 1 * 2.5 / (1 + norm)
    assert index.scores("germany")[2] == pytest.approx(expected)


def test_rrf_rewards_agreement_between_rankers():
    a = [CHUNKS[0], CHUNKS[1], CHUNKS[2]]
    b = [CHUNKS[2], CHUNKS[3], CHUNKS[0]]
    fused = reciprocal_rank_fusion([a, b], rrf_k=60)
    # p1: 1/61 + 1/63, p3: 1/63 + 1/61 (tie, p1 seen first), then p2 and p4 (1/62 each)
    assert [c["doc_id"] for c in fused] == ["p1", "p3", "p2", "p4"]
    assert fused[0]["score"] == pytest.approx(1 / 61 + 1 / 63, abs=1e-6)
    assert len(reciprocal_rank_fusion([a, b], k=2)) == 2


def test_rerank_orders_by_cross_encoder_score():
    def fake_scores(pairs):  # prefers passages mentioning 1889
        return [5.0 if "1889" in passage else 0.1 * i for i, (_, passage) in enumerate(pairs)]

    out = rerank("When was it built?", CHUNKS, k=2, score_fn=fake_scores)
    assert [c["doc_id"] for c in out] == ["p4", "p3"]
    assert out[0]["score"] == 5.0 and "pre_rerank_score" in out[0]
    assert rerank("q", [], k=3, score_fn=fake_scores) == []


@pytest.fixture
def fake_retrievers(monkeypatch):
    index = BM25Index(CHUNKS)
    monkeypatch.setattr(pipeline, "retrieve_bm25", lambda q, d, k: index.search(q, k))
    # the fake "vector" retriever always ranks Lyon, Paris first
    monkeypatch.setattr(pipeline, "retrieve_vector", lambda q, d, k: [CHUNKS[1], CHUNKS[0]][:k])


def test_hybrid_mode_fuses_both_retrievers(fake_retrievers):
    out = pipeline.retrieve("capital of Germany", "hotpotqa", mode="hybrid", k=3)
    # BM25: Berlin, Paris; vector: Lyon, Paris -> Paris is in both lists, so it wins
    assert [c["doc_id"] for c in out] == ["p1", "p3", "p2"]


def test_hybrid_rerank_mode(fake_retrievers, monkeypatch):
    import rag.reranker as reranker

    monkeypatch.setattr(reranker, "_model", lambda: type("M", (), {
        "predict": lambda self, pairs, **kw: [1.0 if "Lyon" in p else 0.0 for _, p in pairs]})())
    out = pipeline.retrieve("capital of Germany", "hotpotqa", mode="hybrid_rerank", k=2)
    assert out[0]["doc_id"] == "p2"


def test_ask_retrieval_only_skips_llm(fake_retrievers, monkeypatch):
    def boom(*a, **kw):
        raise AssertionError("LLM must not be called")

    monkeypatch.setattr(pipeline, "generate_with_usage", boom)
    result = pipeline.ask("capital of Germany", mode="bm25", dataset="hotpotqa", retrieval_only=True)
    assert result["short_answer"] is None and result["abstained"] is None
    assert result["candidates"][0]["doc_id"] == "p3"
