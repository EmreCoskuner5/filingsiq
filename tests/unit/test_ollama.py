"""Ollama is replaced by a fake transport: no model and no network."""

import json

import httpx
import pytest

from filingsiq.config import ConfigError
from filingsiq.rag.chunks import Paragraph
from filingsiq.rag.index import Hit
from filingsiq.rag.ollama import OllamaWriter
from filingsiq.rag.statements import AnswerError, LLMError

URL = "http://localhost:11434"
TEXT = "The Company’s suppliers are in Asia, and it relies on single sources."
HITS = [
    Hit(
        "AAPL", "risk_factors", "1", "2026-09-26", "https://www.sec.gov/a.htm",
        (Paragraph("Outsourcing", 8), Paragraph(TEXT, 8)),
    ),
    Hit(
        "AAPL", "mda", "1", "2026-09-26", "https://www.sec.gov/a.htm",
        (Paragraph("The Company repurchased $85.8 billion of its stock.", 28),),
    ),
]


def ask(reply, *, done_reason="stop", requests=None, status=200, tokens=100, show=None):
    """Answer with an Ollama that replies with this, and records the requests."""

    def respond(request):
        body = json.loads(request.content)
        if request.url.path == "/api/show":
            return httpx.Response(200, json=show or {"capabilities": []})
        if requests is not None:
            requests.append(body)
        if status != 200:
            return httpx.Response(status, json={"error": "too long"})
        content = reply if isinstance(reply, str) else json.dumps(reply)
        return httpx.Response(
            200,
            json={
                "message": {"role": "assistant", "content": content},
                "done_reason": done_reason,
                "prompt_eval_count": tokens,
                "eval_count": 50,
            },
        )

    writer = OllamaWriter("test-model", URL, httpx.MockTransport(respond))
    return writer.answer("A question?", HITS)


def statement(paragraph_id, quote, text="A claim."):
    citation = {"paragraph_id": paragraph_id, "quote": quote}
    return {"statements": [{"text": text, "citations": [citation]}]}


def test_every_paragraph_is_sent_with_its_id():
    requests = []
    answer = ask({"statements": []}, requests=requests)
    [request] = requests
    prompt = request["messages"][1]["content"]
    assert f"[0] Outsourcing\n[1] {TEXT}\n" in prompt
    assert "mda:\n[2] The Company repurchased" in prompt
    assert prompt.endswith("Question: A question?")
    assert "statements" in request["format"]["properties"]
    assert (request["think"], request["truncate"]) == (False, False)
    assert request["options"]["num_ctx"] > 10_000  # Ollama's default can be 4,096
    assert not answer.found
    assert (answer.input_tokens, answer.output_tokens) == (100, 50)


@pytest.mark.parametrize(
    "quote",
    [
        "suppliers are in Asia, and it relies",
        "The Company's  suppliers are in Asia",  # another apostrophe and spacing
        '"it relies on single sources."',
    ],
)
def test_a_real_quote_becomes_a_source(quote):
    [result] = ask(statement(1, quote)).statements
    [source] = result.sources
    assert (source.hit, source.paragraph) == (HITS[0], HITS[0].paragraphs[1])


@pytest.mark.parametrize(
    ("paragraph_id", "quote"),
    [
        (1, "suppliers are in Europe, and it relies"),  # invented
        (2, "suppliers are in Asia, and it"),  # elsewhere, but too short to look up
        (1, "The Company’s"),  # too short to prove anything
        (3, "suppliers are in Asia, and it"),  # no such paragraph
        (-1, "The Company repurchased $85.8 billion"),
    ],
)
def test_a_wrong_quote_is_not_a_source(paragraph_id, quote):
    [result] = ask(statement(paragraph_id, quote)).statements
    assert result.sources == ()


@pytest.mark.parametrize("wrong_id", [0, 2, 99, -1])
def test_a_long_exact_quote_is_found_despite_a_wrong_id(wrong_id):
    quote = "suppliers are in Asia, and it relies on single sources"
    [result] = ask(statement(wrong_id, quote)).statements
    assert [s.paragraph for s in result.sources] == [HITS[0].paragraphs[1]]


def test_a_repeated_sentence_becomes_one_statement():
    first, second = (
        statement(1, "suppliers are in Asia"),
        statement(2, "The Company repurchased $85.8 billion"),
    )
    [result] = ask({"statements": first["statements"] + second["statements"]}).statements
    assert [s.paragraph.page for s in result.sources] == [8, 28]


def test_the_model_cannot_write_without_end():
    requests = []
    ask({"statements": []}, requests=requests)
    schema = requests[0]["format"]
    assert schema["properties"]["statements"]["maxItems"] == 8
    statement_schema = schema["$defs"]["_Statement"]["properties"]
    assert list(statement_schema) == ["citations", "text"]  # the quote comes first
    assert statement_schema["citations"]["maxItems"] == 3
    assert schema["$defs"]["_Citation"]["properties"]["quote"]["maxLength"] == 500


def test_an_unfinished_answer_is_an_error():
    with pytest.raises(AnswerError, match="length"):
        ask({"statements": []}, done_reason="length")


@pytest.mark.parametrize("reply", ["Not JSON", {"other": 1}])
def test_another_format_is_an_error(reply):
    with pytest.raises(AnswerError, match="JSON"):
        ask(reply)


def test_passages_that_do_not_fit_are_an_error():
    with pytest.raises(LLMError, match="400: too long"):
        ask("", status=400)
    with pytest.raises(LLMError, match="read only 10 tokens"):  # cut without an error
        ask({"statements": []}, tokens=10)


def test_a_cloud_model_is_refused():
    with pytest.raises(ConfigError, match="cloud"):
        ask("", show={"remote_host": "https://ollama.com"})


def test_a_missing_model_says_what_to_run():
    transport = httpx.MockTransport(lambda _: httpx.Response(404, json={"error": "x"}))
    with pytest.raises(LLMError, match="ollama pull test-model"):
        OllamaWriter("test-model", URL, transport)


def test_no_server_says_what_to_do():
    def refuse(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(LLMError, match="Start the Ollama app"):
        OllamaWriter("test-model", URL, httpx.MockTransport(refuse))
