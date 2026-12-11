import pytest

from tiny_llm.eval.metrics import corpus_bleu, token_f1


def test_bleu_identical_is_100():
    text = "a qubit can be in a superposition of zero and one"
    assert corpus_bleu([text], [text]) == pytest.approx(100.0)


def test_bleu_no_overlap_is_0():
    assert corpus_bleu(["a qubit is a two level system"], ["completely different words"]) == 0.0


def test_bleu_short_hypothesis_gets_brevity_penalty():
    ref = "the hadamard gate creates an equal superposition of zero and one"
    hyp = "the hadamard gate creates an equal superposition"  # all n-grams match, but short
    assert 0 < corpus_bleu([ref], [hyp]) < 100


def test_token_f1():
    assert token_f1("a b c d", "a b c d") == 1.0
    assert token_f1("a b c d", "x y") == 0.0
    # 2 common words: precision 2/2, recall 2/4 -> F1 = 2/3
    assert token_f1("a b c d", "a b") == pytest.approx(2 / 3)


def test_score_rubric_sheet(tmp_path):
    from tiny_llm.eval.evaluator import score_rubric_sheet, write_rubric_sheet

    rubric = ["correctness", "clarity", "coherence"]
    path = tmp_path / "sheet.csv"
    rows = [{"question": "q1", "answer": "ref1"}, {"question": "q2"}, {"question": "q3"}]
    write_rubric_sheet(rows, rubric, path)
    lines = path.read_text().splitlines()
    assert lines[1].startswith("q1,ref1,")  # reference answer is filled in
    # hand-fill two rows, leave the third unscored
    lines[1] = "q1,,,,5,4,4"
    lines[2] = "q2,,,,2,3,3"
    path.write_text("\n".join(lines) + "\n")

    summary = score_rubric_sheet(path, rubric)
    assert summary["scored_rows"] == 2
    assert summary["mean_correctness"] == 3.5
    assert summary["correct_rate"] == 0.5
