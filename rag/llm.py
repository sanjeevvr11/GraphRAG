"""Thin wrapper around the Groq chat API, with a disk cache, 429 backoff and a request log.

- generate_with_usage(prompt, mode) -> {"text", "input_tokens", "output_tokens",
  "latency_s", "model", "cached"}. The eval runner uses this to report cost.
- generate(prompt) -> text only (what the Phase 1 code calls).

Cache key = sha256(model + generation settings + prompt), so re-running an evaluation
gives identical answers and costs nothing. A cached hit returns the token counts and
latency of the original call, so cost numbers are also identical on re-runs.
"""
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq, RateLimitError

from settings import ROOT, load_config, path_from_root

load_dotenv(ROOT / ".env")


@lru_cache(maxsize=1)
def _client() -> Groq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set. Copy .env.example to .env and add your key.")
    return Groq(api_key=api_key)


# ---------- disk cache ----------

def _request_params(cfg: dict) -> dict:
    """The settings that change the model's output, so they belong in the cache key."""
    params = {
        "model": cfg["model"],
        "temperature": cfg.get("temperature", 0.0),
        "max_tokens": cfg.get("max_tokens", 1024),
    }
    if cfg.get("reasoning_effort"):
        params["reasoning_effort"] = cfg["reasoning_effort"]
    return params


def cache_key(params: dict, prompt: str) -> str:
    blob = json.dumps(params, sort_keys=True) + "\n" + prompt
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _cache_path(cache_dir: Path, key: str) -> Path:
    return cache_dir / key[:2] / f"{key}.json"  # two-level folders keep directories small


def cache_get(cache_dir: Path, key: str) -> dict | None:
    path = _cache_path(cache_dir, key)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def cache_put(cache_dir: Path, key: str, record: dict) -> None:
    path = _cache_path(cache_dir, key)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False)
    tmp.replace(path)  # atomic rename, so a crash never leaves half a file


# ---------- retry with exponential backoff ----------

def backoff_delay(attempt: int, base_s: float, retry_after: float | None) -> float:
    """Wait the server's retry-after if it sent one, otherwise base * 2^attempt."""
    if retry_after is not None:
        return retry_after
    return base_s * (2 ** attempt)


def _retry_after_seconds(err: RateLimitError) -> float | None:
    value = err.response.headers.get("retry-after") if err.response is not None else None
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None


def describe_limit(err: RateLimitError) -> str:
    """Name the Groq limit that was hit, from the error text (e.g. "requests per day (RPD)")."""
    text = str(err)
    for marker, label in (("(RPD)", "requests-per-day cap (RPD; 100/day on the free tier for gpt-oss-120b)"),
                          ("(TPD)", "tokens-per-day cap (TPD)"),
                          ("(RPM)", "requests-per-minute cap (RPM)"),
                          ("(TPM)", "tokens-per-minute cap (TPM)")):
        if marker in text:
            return label
    return "a rate limit (usually a daily cap: requests or tokens)"


def _call_with_retry(params: dict, prompt: str, cfg: dict):
    max_retries = cfg.get("max_retries", 6)
    for attempt in range(max_retries + 1):
        try:
            return _client().chat.completions.create(
                messages=[{"role": "user", "content": prompt}], **params
            )
        except RateLimitError as err:
            delay = backoff_delay(attempt, cfg.get("backoff_base_s", 2.0), _retry_after_seconds(err))
            if attempt == max_retries or delay > cfg.get("backoff_max_s", 120.0):
                raise RuntimeError(
                    f"Groq hit {describe_limit(err)}; the server asks to wait {delay:.0f}s. "
                    "Re-run later: answers already received are cached and will not be "
                    "requested again."
                ) from err
            print(f"  429 rate limit, waiting {delay:.1f}s (retry {attempt + 1}/{max_retries})")
            time.sleep(delay)
    raise AssertionError("unreachable")


# ---------- request log ----------

def log_request(log_file: Path, record: dict, mode: str | None) -> None:
    """Append one line per request: tokens, latency, model, mode. Never the API key."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mode": mode,
        **{k: record[k] for k in ("model", "input_tokens", "output_tokens", "latency_s", "cached")},
    }
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


# ---------- public API ----------

def generate_with_usage(prompt: str, mode: str | None = None) -> dict:
    """Answer one prompt with the model from config.yaml; return text plus usage numbers."""
    cfg = load_config()["llm"]
    params = _request_params(cfg)
    cache_dir = path_from_root(cfg["cache_dir"])
    key = cache_key(params, prompt)

    cached = cache_get(cache_dir, key)
    if cached is not None:
        record = {**cached, "cached": True}
    else:
        start = time.perf_counter()
        response = _call_with_retry(params, prompt, cfg)
        latency = time.perf_counter() - start
        usage = response.usage
        record = {
            "text": (response.choices[0].message.content or "").strip(),
            "input_tokens": usage.prompt_tokens if usage else None,
            "output_tokens": usage.completion_tokens if usage else None,
            "latency_s": round(latency, 4),
            "model": params["model"],
        }
        cache_put(cache_dir, key, record)
        record = {**record, "cached": False}

    log_request(path_from_root(cfg["request_log"]), record, mode)
    return record


def generate(prompt: str, mode: str | None = None) -> str:
    """Send one user prompt to the model named in config.yaml and return its text reply."""
    return generate_with_usage(prompt, mode)["text"]
