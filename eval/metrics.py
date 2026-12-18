"""Scoring functions for the evaluation harness. Pure Python, no models, easy to unit-test.

Answer metrics follow the official SQuAD / HotpotQA scripts: normalize (lowercase, strip
punctuation and the articles a/an/the, collapse spaces), then Exact Match and token F1.
We take the max over the gold answer and its aliases (MuSiQue provides aliases).
"""
import re
import string
from collections import Counter

import numpy as np


# ---------- answer metrics ----------

def normalize_answer(text: str) -> str:
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def _f1_single(prediction: str, gold: str) -> float:
    pred, ref = normalize_answer(prediction), normalize_answer(gold)
    # HotpotQA rule: yes/no answers only score if they match exactly
    if (pred in ("yes", "no", "noanswer") or ref in ("yes", "no", "noanswer")) and pred != ref:
        return 0.0
    pred_tokens, ref_tokens = pred.split(), ref.split()
    common = Counter(pred_tokens) & Counter(ref_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def exact_match(prediction: str, golds: list[str]) -> float:
    pred = normalize_answer(prediction)
    return float(any(pred == normalize_answer(g) for g in golds))


def f1_score(prediction: str, golds: list[str]) -> float:
    return max((_f1_single(prediction, g) for g in golds), default=0.0)


# ---------- retrieval metrics ----------

def recall_at_k(ranked_doc_ids: list[str], gold_doc_ids: list[str], k: int) -> float:
    """Fraction of gold paragraphs that appear in the first k retrieved passages."""
    if not gold_doc_ids:
        return 0.0
    top = set(ranked_doc_ids[:k])
    return sum(g in top for g in gold_doc_ids) / len(gold_doc_ids)


def full_recall_at_k(ranked_doc_ids: list[str], gold_doc_ids: list[str], k: int) -> float:
    """1.0 if *every* gold paragraph is in the first k passages, else 0.0."""
    return float(bool(gold_doc_ids) and recall_at_k(ranked_doc_ids, gold_doc_ids, k) == 1.0)


# ---------- aggregation ----------

def percentile(values: list[float], p: float) -> float | None:
    clean = [v for v in values if v is not None]
    return round(float(np.percentile(clean, p)), 4) if clean else None


def _mean(values: list) -> float | None:
    clean = [v for v in values if v is not None]
    return round(sum(clean) / len(clean), 4) if clean else None


def summarize(rows: list[dict], recall_ks: list[int], full_k: int) -> dict:
    """Average the per-question rows written by run_eval into one metrics dict."""
    metrics = {
        "n": len(rows),
        "em": _mean([r["em"] for r in rows]),
        "f1": _mean([r["f1"] for r in rows]),
    }
    for k in recall_ks:
        metrics[f"recall@{k}"] = _mean([r["recall"][str(k)] for r in rows])
    metrics[f"full_recall@{full_k}"] = _mean([r["full_recall"] for r in rows])
    # abstained / em / f1 are None in retrieval-only runs; _mean then returns None
    metrics["idk_rate"] = _mean([None if r["abstained"] is None else float(r["abstained"]) for r in rows])
    metrics["avg_input_tokens"] = _mean([r["input_tokens"] for r in rows])
    metrics["avg_output_tokens"] = _mean([r["output_tokens"] for r in rows])
    latencies = [r["latency_s"] for r in rows]
    metrics["avg_latency_s"] = _mean(latencies)
    metrics["p95_latency_s"] = percentile(latencies, 95)
    return metrics


def breakdown(rows: list[dict], field: str, recall_ks: list[int], full_k: int) -> dict:
    """Metrics per value of `field` (e.g. type = bridge/comparison, num_hops = 2/3/4)."""
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(str(r[field]), []).append(r)
    return {key: summarize(groups[key], recall_ks, full_k) for key in sorted(groups)}
