import httpx
import pytest
from groq import RateLimitError

import rag.llm as llm
from settings import load_config


class FakeResponse:
    def __init__(self, text):
        msg = type("M", (), {"content": text})()
        self.choices = [type("C", (), {"message": msg})()]
        self.usage = type("U", (), {"prompt_tokens": 120, "completion_tokens": 7})()


class FakeClient:
    """Stands in for Groq: optionally fails with 429 a few times, then answers."""

    def __init__(self, fail_times=0, retry_after="0"):
        self.calls = 0
        self.fail_times = fail_times
        self.retry_after = retry_after
        self.chat = type("Chat", (), {"completions": self})()

    def create(self, messages, **params):
        self.calls += 1
        if self.calls <= self.fail_times:
            request = httpx.Request("POST", "https://api.groq.test")
            response = httpx.Response(429, request=request, headers={"retry-after": self.retry_after})
            raise RateLimitError("rate limited", response=response, body=None)
        return FakeResponse(f"Answer: reply to {messages[0]['content']}")


@pytest.fixture
def fake_env(tmp_path, monkeypatch):
    cfg = {**load_config()}
    cfg["llm"] = {**cfg["llm"], "cache_dir": str(tmp_path / "cache"),
                  "request_log": str(tmp_path / "log.jsonl")}
    monkeypatch.setattr(llm, "load_config", lambda: cfg)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    return cfg


def test_second_call_comes_from_disk_cache(fake_env, monkeypatch):
    client = FakeClient()
    monkeypatch.setattr(llm, "_client", lambda: client)
    first = llm.generate_with_usage("hello", mode="vector")
    second = llm.generate_with_usage("hello", mode="vector")
    assert client.calls == 1
    assert first["cached"] is False and second["cached"] is True
    assert first["text"] == second["text"] == "Answer: reply to hello"
    assert second["input_tokens"] == 120 and second["latency_s"] == first["latency_s"]


def test_cache_key_depends_on_model_and_prompt():
    base = {"model": "m1", "temperature": 0.0}
    assert llm.cache_key(base, "p") == llm.cache_key(dict(base), "p")
    assert llm.cache_key(base, "p") != llm.cache_key(base, "q")
    assert llm.cache_key(base, "p") != llm.cache_key({**base, "model": "m2"}, "p")


def test_retries_on_429_then_succeeds(fake_env, monkeypatch):
    client = FakeClient(fail_times=2)
    monkeypatch.setattr(llm, "_client", lambda: client)
    assert llm.generate("hi") == "Answer: reply to hi"
    assert client.calls == 3


def test_long_retry_after_stops_with_clear_error(fake_env, monkeypatch):
    client = FakeClient(fail_times=1, retry_after="3600")   # e.g. daily cap reached
    monkeypatch.setattr(llm, "_client", lambda: client)
    with pytest.raises(RuntimeError, match="cached"):
        llm.generate("hi")


def test_backoff_doubles_without_retry_after():
    assert [llm.backoff_delay(a, 2.0, None) for a in range(3)] == [2.0, 4.0, 8.0]
    assert llm.backoff_delay(5, 2.0, 1.5) == 1.5


def test_request_log_has_usage_but_no_key(fake_env, monkeypatch, tmp_path):
    monkeypatch.setattr(llm, "_client", lambda: FakeClient())
    llm.generate_with_usage("x", mode="vector")
    line = (tmp_path / "log.jsonl").read_text()
    assert '"mode": "vector"' in line and '"input_tokens": 120' in line
    assert "api" not in line.lower()


def test_describe_limit_names_the_cap():
    from rag.llm import describe_limit

    class E(Exception):
        pass

    assert "RPD" in describe_limit(E("... on requests per day (RPD): Limit 100, Used 100"))
    assert "TPD" in describe_limit(E("... on tokens per day (TPD): Limit 200000"))
    assert "daily cap" in describe_limit(E("something else"))
