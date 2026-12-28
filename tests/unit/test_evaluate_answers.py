import json
from pathlib import Path

import pytest

from filingsiq.rag import evaluate_answers
from filingsiq.rag.chunks import Paragraph
from filingsiq.rag.index import Hit
from filingsiq.rag.statements import Answer, AnswerError, Source, Statement

FILINGS = {"AAPL": "1"}


def write(path, *questions):
    path.write_text(json.dumps({"filings": FILINGS, "questions": list(questions)}))


def test_counts_evidence_warnings_and_refusals(monkeypatch, tmp_path, capsys):
    paragraph = Paragraph("We use single sources.", 8)
    hit = Hit("AAPL", "mda", "1", "2026-09-26", "url", (paragraph,))
    answers = {
        "Good?": (
            Statement("Single sources.", (Source(hit, paragraph),)),
            Statement("Costs rose 9%.", (Source(hit, paragraph),)),
            Statement("From memory.", ()),
        ),
        "Missed?": (),
        "Unknown?": (),
        "Invented?": (Statement("Yes.", ()),),
    }
    evidence = [{"page": 8, "quote": "single sources"}]
    write(
        tmp_path / "a.json",
        {"ticker": "AAPL", "question": "Good?", "evidence": evidence},
        {"ticker": "AAPL", "question": "Missed?", "evidence": evidence},
        {"ticker": "AAPL", "question": "Blocked?", "evidence": evidence},
    )
    write(
        tmp_path / "u.json",
        {"ticker": "AAPL", "question": "Unknown?"},
        {"ticker": "AAPL", "question": "Invented?"},
    )

    class FakeIndex:
        def __init__(self, *args):
            pass

        def search(self, question, **kwargs):
            return [hit]

    class FakeWriter:
        def answer(self, question, hits):
            if question == "Blocked?":
                raise AnswerError("stopped early")
            return Answer(answers[question], "test-model", 10, 2)

    monkeypatch.setattr(evaluate_answers, "DATASET", tmp_path / "a.json")
    monkeypatch.setattr(evaluate_answers, "UNANSWERABLE", tmp_path / "u.json")
    monkeypatch.setattr(evaluate_answers, "FilingIndex", FakeIndex)
    monkeypatch.setattr(evaluate_answers, "Embedder", lambda: None)
    monkeypatch.setattr(evaluate_answers, "OllamaWriter", lambda *args: FakeWriter())
    evaluate_answers.main([])
    output = " ".join(capsys.readouterr().out.split())
    assert "answered 1/3" in output
    assert "cites the listed evidence 1/3" in output
    assert "unanswerable, and not found 1/2" in output
    assert "failed, no usable answer 1" in output
    assert "statements without a source 2/4" in output
    assert "statements with other numbers 1/4" in output
    assert "tokens 40 input, 8 output" in output


@pytest.mark.parametrize("words", [["chief executive", "Beats"], ["Huang"]])
def test_unanswerable_topics_are_not_in_the_filing(words):
    """Skipped without the sections."""
    ticker = "AAPL" if "Beats" in words else "NVDA"
    paths = list(Path("data/sections", ticker).glob("*/sections.json"))
    if not paths:
        pytest.skip(f"no {ticker} sections")
    for path in paths:
        text = path.read_text(encoding="utf-8")
        assert not [word for word in words if word in text]
