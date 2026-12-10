"""Thin wrapper around the Groq chat API. The rest of the code only calls generate()."""
import os
from functools import lru_cache

from dotenv import load_dotenv
from groq import Groq

from settings import ROOT, load_config

load_dotenv(ROOT / ".env")


@lru_cache(maxsize=1)
def _client() -> Groq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set. Copy .env.example to .env and add your key.")
    return Groq(api_key=api_key)


def generate(prompt: str) -> str:
    """Send one user prompt to the model named in config.yaml and return its text reply."""
    cfg = load_config()["llm"]
    response = _client().chat.completions.create(
        model=cfg["model"],
        messages=[{"role": "user", "content": prompt}],
        temperature=cfg.get("temperature", 0.0),
        max_tokens=cfg.get("max_tokens", 1024),
    )
    return (response.choices[0].message.content or "").strip()
