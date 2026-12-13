from eval.metrics import (
    breakdown, exact_match, f1_score, full_recall_at_k, normalize_answer, percentile,
    recall_at_k, summarize,
)


def test_normalize_strips_case_punctuation_articles():
    assert normalize_answer("The  Beatles!") == "beatles"
    assert normalize_answer("An apple, a day") == "apple day"


def test_exact_match_uses_aliases():
    assert exact_match("NYC", ["New York City", "NYC"]) == 1.0
    assert exact_match("Boston", ["New York City", "NYC"]) == 0.0


def test_f1_partial_overlap():
    # pred tokens: [barack, obama]; gold: [barack, hussein, obama] -> P=1, R=2/3
    assert abs(f1_score("Barack Obama", ["Barack Hussein Obama"]) - 0.8) < 1e-9


def test_f1_takes_max_over_aliases():
    assert f1_score("Obama", ["Barack Hussein Obama", "Obama"]) == 1.0


def test_f1_yes_no_must_match_exactly():
    assert f1_score("yes", ["no"]) == 0.0
    assert f1_score("yes it is", ["yes"]) == 0.0
    assert f1_score("Yes.", ["yes"]) == 1.0


def test_recall_at_k():
    ranked = ["a", "x", "b", "y"]
    assert recall_at_k(ranked, ["a", "b"], 2) == 0.5
    assert recall_at_k(ranked, ["a", "b"], 3) == 1.0
    assert recall_at_k(ranked, [], 3) == 0.0


def test_full_recall_needs_every_gold_paragraph():
    assert full_recall_at_k(["a", "b", "c"], ["a", "c"], 3) == 1.0
    assert full_recall_at_k(["a", "b", "c"], ["a", "z"], 3) == 0.0


def test_percentile():
    assert percentile([1, 2, 3, 4, 5], 50) == 3.0
    assert percentile([], 95) is None


def _row(em, hops, abstained=False, latency=1.0):
    return {"em": em, "f1": em, "recall": {"2": em, "5": 1.0}, "full_recall": em,
            "abstained": abstained, "input_tokens": 100, "output_tokens": 10,
            "latency_s": latency, "num_hops": hops, "type": f"{hops}hop"}


def test_summarize_and_breakdown():
    rows = [_row(1.0, 2), _row(0.0, 2, abstained=True), _row(0.0, 3, latency=3.0)]
    m = summarize(rows, [2, 5], 5)
    assert m["n"] == 3
    assert m["em"] == round(1 / 3, 4)
    assert m["idk_rate"] == round(1 / 3, 4)
    assert m["recall@5"] == 1.0
    by_hops = breakdown(rows, "num_hops", [2, 5], 5)
    assert set(by_hops) == {"2", "3"}
    assert by_hops["2"]["em"] == 0.5 and by_hops["3"]["n"] == 1
