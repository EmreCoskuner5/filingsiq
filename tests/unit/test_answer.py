"""The Claude API is replaced by a fake transport under the real SDK: no network."""

import json

import anthropic
import httpx2
import pytest

from filingsiq.config import ConfigError
from filingsiq.rag.answer import (
    NOT_FOUND,
    AnswerError,
    answer_question,
    create_client,
    format_answer,
)
from filingsiq.rag.chunks import Paragraph
from filingsiq.rag.index import Hit

HITS = [
    Hit(
        "AAPL", "risk_factors", "1", "2026-09-26", "https://www.sec.gov/a.htm",
        (Paragraph("Outsourcing", 8), Paragraph("Apple uses single sources.", 8)),
    ),
    Hit(
        "AAPL", "mda", "1", "2026-09-26", "https://www.sec.gov/a.htm",
        (Paragraph("Apple repurchased $85.8 billion of its stock.", 28),),
    ),
]


def text(value, *citations):
    """A text block citing (document, first paragraph, end paragraph) ranges."""
    return {
        "type": "text",
        "text": value,
        "citations": [
            {
                "type": "content_block_location",
                "cited_text": "",
                "document_index": document,
                "document_title": None,
                "start_block_index": start,
                "end_block_index": end,
            }
            for document, start, end in citations
        ] or None,
    }


def ask(*content, stop_reason="end_turn", requests=None):
    def respond(request):
        if requests is not None:
            requests.append(json.loads(request.content))
        return httpx2.Response(
            200,
            json={
                "id": "msg_1", "type": "message", "role": "assistant",
                "model": "test-model", "content": list(content),
                "stop_reason": stop_reason, "stop_sequence": None,
                "usage": {"input_tokens": 100, "output_tokens": 20},
            },
        )

    client = anthropic.Anthropic(
        api_key="test",
        http_client=httpx2.Client(transport=httpx2.MockTransport(respond)),
    )
    return answer_question(client, "test-model", "A question?", HITS)


def test_the_request_has_one_citable_document_per_chunk():
    requests = []
    ask(text("Yes.", (0, 1, 2)), requests=requests)
    [request] = requests
    *documents, question = request["messages"][0]["content"]
    assert question == {"type": "text", "text": "A question?"}
    assert [d["citations"] for d in documents] == [{"enabled": True}] * 2
    assert documents[0]["title"] == (
        "AAPL 10-K for period ending 2026-09-26, risk_factors"
    )
    assert [c["text"] for c in documents[0]["source"]["content"]] == [
        "Outsourcing", "Apple uses single sources.",
    ]


def test_citations_point_to_our_own_paragraphs():
    answer = ask(
        {"type": "thinking", "thinking": "", "signature": "x"},
        text("- Apple uses "),
        text("single sources", (0, 1, 2)),
        text(".\n- It bought back "),
        text("$85.8 billion of stock.", (1, 0, 1)),
    )
    first, second = answer.statements
    assert first.text == "Apple uses single sources."
    assert [s.paragraph for s in first.sources] == [HITS[0].paragraphs[1]]
    assert second.text == "It bought back $85.8 billion of stock."
    assert [s.hit for s in second.sources] == [HITS[1]]
    assert "WARNING" not in format_answer(answer)


def test_a_statement_without_a_source_is_marked():
    answer = ask(text("Cited.", (0, 1, 2)), text("\nFrom memory."))
    lines = format_answer(answer).split("\n")
    assert lines[:2] == ["Cited. [1]", "From memory. (WARNING: no source)"]


@pytest.mark.parametrize(
    ("statement", "unsupported"),
    [
        ("It bought back $85.8 billion in 2026.", []),
        ("It bought back $86 billion.", ["86"]),
        ("It bought back 1,234 shares, or 5%.", ["1,234", "5"]),
        ("The 10-K does not name the H20 chip.", []),
    ],
)
def test_numbers_must_be_in_the_cited_paragraph(statement, unsupported):
    [result] = ask(text(statement, (1, 0, 1))).statements
    assert result.unsupported_numbers == unsupported


def test_a_question_without_an_answer_is_not_found():
    answer = ask(text(f"{NOT_FOUND}\n"))
    assert not answer.found
    assert format_answer(answer).startswith("Not found")


@pytest.mark.parametrize("stop_reason", ["refusal", "max_tokens"])
def test_an_unfinished_answer_is_an_error(stop_reason):
    with pytest.raises(AnswerError, match=stop_reason):
        ask(text("Apple uses", (0, 1, 2)), stop_reason=stop_reason)


def test_an_empty_answer_is_an_error():
    with pytest.raises(AnswerError, match="empty"):
        ask()


def test_output_lists_each_source_once_with_its_page():
    answer = ask(text("One.", (1, 0, 1)), text("\nTwo.", (1, 0, 1), (0, 1, 2)))
    output = format_answer(answer)
    assert output.startswith("One. [1]\nTwo. [1] [2]\n\nSources\n")
    assert "[1] AAPL 10-K for period ending 2026-09-26, mda, p. 28" in output
    assert output.count("Apple repurchased $85.8 billion") == 1


def test_a_missing_key_says_what_to_do(monkeypatch, tmp_path):
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))  # no stored sign-in either
    with pytest.raises(ConfigError, match="ANTHROPIC_API_KEY"):
        create_client()
