import pytest

from filingsiq.rag.answer import format_answer
from filingsiq.rag.chunks import Paragraph
from filingsiq.rag.index import Hit
from filingsiq.rag.statements import Answer, Source, Statement


def source(text, page):
    paragraph = Paragraph(text, page)
    hit = Hit("AAPL", "mda", "1", "2026-09-26", "https://www.sec.gov/a.htm", (paragraph,))
    return Source(hit, paragraph)


SUPPLIERS = source("Apple uses single sources.", 8)
BUYBACK = source("Apple repurchased $85.8 billion of its stock.", 28)


def output(*statements):
    return format_answer(Answer(statements, "test-model", 100, 20))


def test_output_lists_each_source_once_with_its_page():
    text = output(
        Statement("One.", (BUYBACK,)), Statement("Two.", (BUYBACK, SUPPLIERS))
    )
    assert text.startswith("One. [1]\nTwo. [1] [2]\n\nSources\n")
    assert "[1] AAPL 10-K for period ending 2026-09-26, mda, p. 28" in text
    assert text.count(BUYBACK.paragraph.text) == 1


def test_a_statement_without_a_source_is_marked():
    lines = output(Statement("Cited.", (SUPPLIERS,)), Statement("Guess.", ())).split("\n")
    assert lines[:2] == ["Cited. [1]", "Guess. (WARNING: no source)"]


@pytest.mark.parametrize(
    ("text", "unsupported"),
    [
        ("It bought back $85.8 billion in 2026.", []),
        ("It bought back $86 billion.", ["86"]),
        ("It bought back 1,234 shares, or 5%.", ["1,234", "5"]),
        ("The 10-K does not name the H20 chip.", []),
    ],
)
def test_numbers_must_be_in_the_cited_paragraph(text, unsupported):
    statement = Statement(text, (BUYBACK,))
    assert statement.unsupported_numbers == unsupported
    assert ("WARNING: not in the source" in output(statement)) == bool(unsupported)


def test_an_empty_answer_is_not_found():
    assert output().startswith("Not found")
