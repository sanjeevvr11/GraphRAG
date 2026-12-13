import pytest

from eval.download_data import build_corpus as build_hotpot
from eval.download_musique import build_corpus as build_musique, num_hops, stratified_sample
from ingest.build_index import chunk_words, make_chunks


def test_chunk_short_text_is_one_chunk():
    assert chunk_words("one two three", size=5, overlap=1) == ["one two three"]


def test_chunk_long_text_overlaps():
    text = " ".join(str(i) for i in range(10))
    chunks = chunk_words(text, size=4, overlap=1)
    assert chunks == ["0 1 2 3", "3 4 5 6", "6 7 8 9"]


def test_make_chunks_keeps_doc_id_and_title():
    chunks = make_chunks([{"doc_id": "p00001", "title": "T", "text": "a b c"}], 200, 40)
    assert chunks[0]["id"] == "p00001_c0"
    assert chunks[0]["metadata"] == {"title": "T", "doc_id": "p00001", "chunk_index": 0}


def test_hotpot_corpus_dedupes_titles_and_maps_gold_ids():
    examples = [
        {"_id": "q1", "question": "?", "answer": "A", "type": "bridge",
         "context": [["X", ["x1 ", "x2"]], ["Y", ["y"]]], "supporting_facts": [["Y", 0], ["X", 1]]},
        {"_id": "q2", "question": "?", "answer": "B", "type": "comparison",
         "context": [["Y", ["y"]], ["Z", ["z"]]], "supporting_facts": [["Z", 0]]},
    ]
    questions, corpus = build_hotpot(examples)
    assert [c["doc_id"] for c in corpus] == ["p00000", "p00001", "p00002"]
    assert corpus[0]["text"] == "x1 x2"
    assert questions[0]["supporting_titles"] == ["X", "Y"]
    assert questions[0]["supporting_doc_ids"] == ["p00000", "p00001"]
    assert questions[1]["supporting_doc_ids"] == ["p00002"]
    assert questions[0]["num_hops"] == 2 and questions[0]["answer_aliases"] == []


def _musique(qid, hops, paragraphs=None, answerable=True):
    return {
        "id": qid, "question": f"q {qid}", "answer": "ans", "answer_aliases": ["alias"],
        "answerable": answerable,
        "question_decomposition": [{"question": "sub", "answer": "a"}] * hops,
        "paragraphs": paragraphs or [],
    }


def test_num_hops_from_decomposition_and_checks_id():
    assert num_hops(_musique("3hop1__1_2_3", 3)) == 3
    with pytest.raises(ValueError):
        num_hops(_musique("2hop__1_2", 3))


def test_stratified_sample_is_balanced_interleaved_and_deterministic():
    pool = [_musique(f"{h}hop__{i}", h) for h in (2, 3, 4) for i in range(10)]
    pool.append(_musique("2hop__x", 2, answerable=False))
    a = stratified_sample(pool, {2: 3, 3: 3, 4: 3}, seed=1)
    b = stratified_sample(list(reversed(pool)), {2: 3, 3: 3, 4: 3}, seed=1)
    assert [e["id"] for e in a] == [e["id"] for e in b]
    assert [num_hops(e) for e in a] == [2, 3, 4] * 3
    assert all(e["answerable"] for e in a)


def test_stratified_sample_errors_when_too_few():
    with pytest.raises(ValueError):
        stratified_sample([_musique("2hop__1", 2)], {2: 2}, seed=0)


def test_musique_corpus_dedupes_and_tracks_gold_by_doc_id():
    shared = {"title": "Same", "paragraph_text": "shared text", "is_supporting": True}
    ex1 = _musique("2hop__1", 2, [shared, {"title": "Same", "paragraph_text": "other", "is_supporting": False},
                                  {"title": "G", "paragraph_text": "g", "is_supporting": True}])
    ex2 = _musique("2hop__2", 2, [dict(shared, is_supporting=False)])
    questions, corpus = build_musique([ex1, ex2])
    assert len(corpus) == 3                      # same title, different text -> two docs
    assert questions[0]["supporting_doc_ids"] == ["m00000", "m00002"]
    assert questions[0]["supporting_titles"] == ["G", "Same"]
    assert questions[1]["supporting_doc_ids"] == []
    assert questions[0]["type"] == "2hop" and questions[0]["answer_aliases"] == ["alias"]
