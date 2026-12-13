"""Print a side-by-side table of saved evaluation runs, overall and by type / hop count.

Run: python -m eval.compare eval/results/baseline_hotpotqa.json eval/results/baseline_musique.json
     python -m eval.compare              (no arguments: every run in eval/results/)
"""
import argparse
import json
from pathlib import Path

from settings import load_config, path_from_root


def load_results(paths: list[Path]) -> list[dict]:
    runs = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            runs.append(json.load(f))
    return runs


def _fmt(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.3f}" if abs(value) < 10 else f"{value:.0f}"
    return str(value)


def format_table(headers: list[str], rows: list[list]) -> str:
    cells = [headers] + [[_fmt(v) for v in row] for row in rows]
    widths = [max(len(row[i]) for row in cells) for i in range(len(headers))]
    lines = ["  ".join(c.ljust(w) for c, w in zip(row, widths)) for row in cells]
    lines.insert(1, "  ".join("-" * w for w in widths))
    return "\n".join(lines)


def overall_table(runs: list[dict]) -> str:
    sample = runs[0]["metrics"]["overall"]
    recall_cols = [k for k in sample if k.startswith("recall@")]
    full_col = next(k for k in sample if k.startswith("full_recall@"))
    headers = ["run", "dataset", "mode", "n", "EM", "F1", *recall_cols, full_col,
               "IDK", "in_tok", "out_tok", "avg_s", "p95_s"]
    rows = []
    for r in runs:
        m = r["metrics"]["overall"]
        rows.append([r["run_name"], r["dataset"], r["mode"], m["n"], m["em"], m["f1"],
                     *[m.get(c) for c in recall_cols], m.get(full_col), m["idk_rate"],
                     m["avg_input_tokens"], m["avg_output_tokens"], m["avg_latency_s"], m["p95_latency_s"]])
    return format_table(headers, rows)


def breakdown_table(runs: list[dict], key: str, label: str) -> str | None:
    """One row per (run, group). Skipped when every run has a single group."""
    if all(len(r["metrics"][key]) <= 1 for r in runs):
        return None
    full_col = next(k for k in runs[0]["metrics"]["overall"] if k.startswith("full_recall@"))
    headers = ["run", label, "n", "EM", "F1", "recall@5", full_col, "IDK"]
    rows = []
    for r in runs:
        for group, m in r["metrics"][key].items():
            rows.append([r["run_name"], group, m["n"], m["em"], m["f1"], m.get("recall@5"),
                         m.get(full_col), m["idk_rate"]])
    return format_table(headers, rows)


def print_comparison(runs: list[dict]) -> None:
    print("\nOverall\n" + overall_table(runs))
    for key, label in (("by_num_hops", "hops"), ("by_type", "type")):
        table = breakdown_table(runs, key, label)
        if table:
            print(f"\nBy {label}\n{table}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare saved evaluation runs")
    parser.add_argument("files", nargs="*", type=Path)
    args = parser.parse_args()
    files = args.files or sorted(
        p for p in path_from_root(load_config()["eval"]["results_dir"]).glob("*.json")
    )
    if not files:
        raise SystemExit("No result files found. Run: python -m eval.run_eval ...")
    print_comparison(load_results(files))


if __name__ == "__main__":
    main()
