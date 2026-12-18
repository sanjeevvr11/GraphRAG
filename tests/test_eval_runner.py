import json

import eval.run_eval as run_eval
from eval.analyze_failures import label_failure, sample_failures
from eval.compare import load_results, overall_table, print_comparison

QUESTIONS = [
    {"id": "q1", "question": "Q1", "answer": "Paris", "answer_aliases": [], "type": "2hop",
     "num_hops": 2, "supporting_titles": ["A", "B"], "supporting_doc_ids": ["d1", "d2"]},
    {"id": "q2", "question": "Q2", "answer": "Rome", "answer_aliases": ["Roma"], "type": "3hop1",
     "num_hops": 3, "supporting_titles": ["C"], "supporting_doc_ids": ["d3"]},
    {"id": "q3", "question": "Q3", "answer": "Oslo", "answer_aliases": [], "type": "4hop1",
     "num_hops": 4, "supporting_titles": ["E", "F"], "supporting_doc_ids": ["d5", "d6"]},
]
# what the fake pipeline "retrieves" and "answers" for each question
FAKE = {
    "Q1": (["d1", "d2", "x", "y", "z"], "Paris"),      # correct, full recall
    "Q2": (["x", "y", "z", "w", "v", "d3"], "Roma"),   # alias correct; gold only at rank 6
    "Q3": (["d5", "x", "y", "z", "w"], "I don't know"),  # partial retrieval, abstains
}


def fake_ask(question, mode, dataset):
    ids, answer = FAKE[question]
    chunks = [{"doc_id": i, "title": i.upper(), "text": ""} for i in ids]
    return {"answer": f"Answer: {answer}", "short_answer": answer,
            "abstained": answer == "I don't know", "sources": chunks[:5], "candidates": chunks,
            "usage": {"model": "fake", "input_tokens": 100, "output_tokens": 10,
                      "llm_latency_s": 0.5, "retrieval_latency_s": 0.1, "cached": False}}


def test_run_writes_results_and_details(tmp_path, monkeypatch):
    monkeypatch.setattr(run_eval, "load_questions", lambda d: QUESTIONS)
    summary = run_eval.run("musique", "vector", None, "t", ask_fn=fake_ask, results_dir=tmp_path)

    saved = json.loads((tmp_path / "t.json").read_text())
    assert saved == json.loads(json.dumps(summary))
    for key in ("run_name", "mode", "dataset", "num_questions", "metrics", "config",
                "git_commit", "timestamp"):
        assert key in saved
    overall = saved["metrics"]["overall"]
    assert overall["n"] == 3
    assert overall["em"] == round(2 / 3, 4)
    assert overall["recall@5"] == round((1 + 0 + 0.5) / 3, 4)
    assert overall["recall@10"] == round((1 + 1 + 0.5) / 3, 4)
    assert overall["full_recall@5"] == round(1 / 3, 4)
    assert overall["idk_rate"] == round(1 / 3, 4)
    assert overall["avg_latency_s"] == 0.6
    assert set(saved["metrics"]["by_num_hops"]) == {"2", "3", "4"}

    details = [json.loads(line) for line in (tmp_path / "t_details.jsonl").read_text().splitlines()]
    assert [d["correct"] for d in details] == [True, True, False]
    assert details[2]["retrieved_titles"] == ["D5", "X", "Y", "Z", "W"]


def test_failure_labels(tmp_path, monkeypatch):
    base = {"correct": False, "gold_doc_ids": ["a", "b"]}
    assert label_failure({**base, "retrieved_doc_ids": ["x"]}) == "retrieval_miss"
    assert label_failure({**base, "retrieved_doc_ids": ["a", "x"]}) == "partial_retrieval"
    assert label_failure({**base, "retrieved_doc_ids": ["b", "a"]}) == "generation_error"
    rows = [{**base, "id": i} for i in range(30)] + [{"correct": True, "id": 99}]
    picked = sample_failures(rows, 20, seed=42)
    assert len(picked) == 20 and all(not r["correct"] for r in picked)
    assert picked == sample_failures(rows, 20, seed=42)


def test_compare_table(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run_eval, "load_questions", lambda d: QUESTIONS)
    run_eval.run("musique", "vector", 2, "a", ask_fn=fake_ask, results_dir=tmp_path)
    run_eval.run("musique", "vector", 3, "b", ask_fn=fake_ask, results_dir=tmp_path)
    runs = load_results([tmp_path / "a.json", tmp_path / "b.json"])
    table = overall_table(runs)
    assert "recall@10" in table and "full_recall@5" in table
    print_comparison(runs)
    out = capsys.readouterr().out
    assert "By hops" in out


def test_retrieval_only_run_scores_recall_without_answers(tmp_path, monkeypatch):
    monkeypatch.setattr(run_eval, "load_questions", lambda d: QUESTIONS)

    def ask_no_llm(question, mode, dataset, retrieval_only=False):
        assert retrieval_only
        result = fake_ask(question, mode, dataset)
        result.update(answer=None, short_answer=None, abstained=None)
        return result

    summary = run_eval.run("musique", "hybrid", None, "r", ask_fn=ask_no_llm,
                           results_dir=tmp_path, retrieval_only=True)
    overall = summary["metrics"]["overall"]
    assert summary["retrieval_only"] is True
    assert overall["em"] is None and overall["idk_rate"] is None
    assert overall["recall@10"] == round((1 + 1 + 0.5) / 3, 4)
    print_comparison([summary])   # None metrics print as "-"
