import pytest

import rag.pipeline as pipeline


@pytest.mark.parametrize("reply, expected", [
    ("Answer: Paris\nExplanation: It is the capital [France].", "Paris"),
    ("answer: 1923 [Some Film].", "1923"),
    ("**Answer:** yes\nExplanation: ...", "yes"),
    ("Answer: I don't know", "I don't know"),
    ("Paris is the answer [France]", "Paris is the answer"),   # no Answer: line -> first line
])
def test_parse_answer(reply, expected):
    assert pipeline.parse_answer(reply) == expected


def test_is_abstention():
    assert pipeline.is_abstention("I don't know")
    assert pipeline.is_abstention("i do not know.")
    assert not pipeline.is_abstention("Known for jazz")


def test_unknown_and_future_modes():
    with pytest.raises(ValueError):
        pipeline.retrieve("q", "hotpotqa", mode="nope")
    with pytest.raises(NotImplementedError):
        pipeline.retrieve("q", "hotpotqa", mode="graph")


def test_ask_gives_top_k_to_llm_and_keeps_candidates(monkeypatch):
    chunks = [{"title": f"T{i}", "doc_id": f"p{i}", "text": f"text {i}", "score": 1 - i / 10}
              for i in range(10)]
    seen = {}

    def fake_generate(prompt, mode=None):
        seen["prompt"] = prompt
        return {"text": "Answer: T0 [T0]\nExplanation: ...", "input_tokens": 50,
                "output_tokens": 5, "latency_s": 0.2, "model": "fake", "cached": False}

    monkeypatch.setattr(pipeline, "retrieve_vector", lambda q, d, k: chunks[:k])
    monkeypatch.setattr(pipeline, "generate_with_usage", fake_generate)
    result = pipeline.ask("which?", mode="vector", dataset="hotpotqa")
    assert result["short_answer"] == "T0" and not result["abstained"]
    assert len(result["sources"]) == 5 and len(result["candidates"]) == 10
    assert "[T4]" in seen["prompt"] and "[T5]" not in seen["prompt"]
    assert result["usage"]["input_tokens"] == 50
