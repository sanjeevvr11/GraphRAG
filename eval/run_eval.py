"""Run the pipeline over a dataset's questions and score every answer.

Run: python -m eval.run_eval --dataset hotpotqa --mode vector --n 300 --name baseline_hotpotqa
     python -m eval.run_eval --dataset musique --mode hybrid_rerank --n 50 --retrieval-only
       (--retrieval-only scores Recall@k without calling the LLM: free, and takes minutes)

Writes (to eval.results_dir in config.yaml):
  <name>.json            run name, mode, dataset, n, metrics (overall, by type, by hop
                         count), config snapshot, git commit, timestamp
  <name>_details.jsonl   one row per question for failure analysis

LLM answers come from the disk cache when available, so a re-run (or a run that stopped
on a rate limit) costs nothing for questions already answered.
"""
import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from tqdm import tqdm

from eval.data_io import load_questions, write_jsonl
from eval.metrics import breakdown, exact_match, f1_score, full_recall_at_k, recall_at_k, summarize
from settings import DATASETS, ROOT, load_config, path_from_root


def score_question(q: dict, result: dict, recall_ks: list[int], full_k: int) -> dict:
    """Turn one pipeline result into a details row with all per-question metrics."""
    golds = [q["answer"], *q.get("answer_aliases", [])]
    ranked_ids = [c["doc_id"] for c in result["candidates"]]
    gold_ids = q["supporting_doc_ids"]
    usage = result["usage"]
    prediction = result["short_answer"]
    answered = prediction is not None          # None in --retrieval-only runs
    em = exact_match(prediction, golds) if answered else None
    return {
        "id": q["id"],
        "question": q["question"],
        "type": q["type"],
        "num_hops": q["num_hops"],
        "gold": q["answer"],
        "gold_aliases": q.get("answer_aliases", []),
        "predicted": prediction,
        "raw_answer": result["answer"],
        "correct": em == 1.0 if answered else None,
        "em": em,
        "f1": round(f1_score(prediction, golds), 4) if answered else None,
        "abstained": result["abstained"],
        "gold_titles": q["supporting_titles"],
        "gold_doc_ids": gold_ids,
        "retrieved_titles": [s["title"] for s in result["sources"]],   # what the LLM saw
        "retrieved_doc_ids": [s["doc_id"] for s in result["sources"]],
        "ranked_doc_ids": ranked_ids,                                   # all candidates
        "recall": {str(k): round(recall_at_k(ranked_ids, gold_ids, k), 4) for k in recall_ks},
        "full_recall": full_recall_at_k(ranked_ids, gold_ids, full_k),
        "model": usage["model"],
        "input_tokens": usage["input_tokens"],
        "output_tokens": usage["output_tokens"],
        # LLM latency is the original call's (stored in the cache), so re-runs report the same
        "latency_s": round(usage["llm_latency_s"] + usage["retrieval_latency_s"], 4),
        "cached": usage["cached"],
    }


def git_info() -> dict:
    def git(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        except OSError:
            return ""
    return {"git_commit": git("rev-parse", "HEAD") or None, "git_dirty": bool(git("status", "--porcelain"))}


def run(dataset: str, mode: str, n: int | None, name: str,
        ask_fn: Callable[..., dict] | None = None, results_dir: Path | None = None,
        retrieval_only: bool = False) -> dict:
    cfg = load_config()
    if ask_fn is None:
        from rag.pipeline import ask as ask_fn  # imported here so tests can run without models
    recall_ks = cfg["eval"]["recall_ks"]
    full_k = cfg["eval"]["full_recall_k"]
    if max(recall_ks) > cfg["retrieval"]["candidate_k"]:
        raise SystemExit("retrieval.candidate_k must be >= the largest eval.recall_ks value")

    questions = load_questions(dataset)[:n] if n else load_questions(dataset)
    rows = []
    for q in tqdm(questions, desc=f"{name} ({dataset}, {mode})"):
        if retrieval_only:
            result = ask_fn(q["question"], mode=mode, dataset=dataset, retrieval_only=True)
        else:
            result = ask_fn(q["question"], mode=mode, dataset=dataset)
        rows.append(score_question(q, result, recall_ks, full_k))

    summary = {
        "run_name": name,
        "mode": mode,
        "dataset": dataset,
        "num_questions": len(rows),
        "retrieval_only": retrieval_only,
        "metrics": {
            "overall": summarize(rows, recall_ks, full_k),
            "by_type": breakdown(rows, "type", recall_ks, full_k),
            "by_num_hops": breakdown(rows, "num_hops", recall_ks, full_k),
        },
        "llm_cache_hits": sum(r["cached"] for r in rows),
        "config": cfg,
        **git_info(),
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    out_dir = results_dir or path_from_root(cfg["eval"]["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{name}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    write_jsonl(out_dir / f"{name}_details.jsonl", rows)
    print(f"Saved {out_dir / f'{name}.json'} and {name}_details.jsonl")
    return summary


def main() -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Evaluate one retrieval mode on one dataset")
    parser.add_argument("--dataset", default=cfg["eval"]["default_dataset"], choices=DATASETS)
    from rag.pipeline import IMPLEMENTED_MODES

    parser.add_argument("--mode", default="vector", choices=IMPLEMENTED_MODES)
    parser.add_argument("--n", type=int, default=None, help="first N questions (default: all)")
    parser.add_argument("--name", default=None, help="result file name (default: <dataset>_<mode>)")
    parser.add_argument("--retrieval-only", action="store_true",
                        help="score retrieval (Recall@k) only; skip the LLM, so no Groq quota is used")
    args = parser.parse_args()

    name = args.name or f"{args.dataset}_{args.mode}" + ("_retrieval" if args.retrieval_only else "")
    summary = run(args.dataset, args.mode, args.n, name, retrieval_only=args.retrieval_only)

    from eval.compare import print_comparison
    print_comparison([summary])


if __name__ == "__main__":
    main()
