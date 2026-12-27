import pytest

from filingsiq.rag.chunks import Paragraph, chunk_blocks
from filingsiq.sec.sections import Block


def chunk(*texts, max_tokens=10):
    """Chunk paragraphs on page 1, counting words instead of model tokens."""
    blocks = [Block("paragraph", text, 1) for text in texts]
    chunks = chunk_blocks(blocks, lambda text: len(text.split()), max_tokens)
    return [c.text.split("\n") for c in chunks]


def test_packs_whole_paragraphs_up_to_the_limit():
    assert chunk("One two three four.", "Five six seven eight.", "Nine ten eleven.") == [
        ["One two three four.", "Five six seven eight."],
        ["Nine ten eleven."],
    ]


def test_every_paragraph_keeps_its_page():
    blocks = [Block("paragraph", "First.", 6), Block("paragraph", "Second.", 7)]
    [result] = chunk_blocks(blocks, lambda text: 1)
    assert result.paragraphs == (Paragraph("First.", 6), Paragraph("Second.", 7))


def test_a_heading_moves_to_the_text_below_it():
    assert chunk("One two three four five six.", "Supply Risks", "A b c d e.") == [
        ["One two three four five six."],
        ["Supply Risks", "A b c d e."],
    ]


def test_a_long_paragraph_is_split_between_sentences():
    assert chunk("One two three. Four five six. Seven eight.", max_tokens=6) == [
        ["One two three. Four five six."],
        ["Seven eight."],
    ]


def test_a_sentence_is_never_cut():
    assert chunk("One two three four five.", max_tokens=3) == [
        ["One two three four five."]
    ]


@pytest.mark.parametrize("max_tokens", [2, 3, 5, 8, 100])
def test_no_text_is_lost(max_tokens):
    texts = ["Heading", "Other Heading", "One two three. Four five.", "• bullet", "End."]
    chunks = chunk(*texts, max_tokens=max_tokens)
    assert " ".join(p for c in chunks for p in c) == " ".join(texts)


def test_tables_are_left_out():
    blocks = [Block("table", "a | 1", 1), Block("paragraph", "Text.", 1)]
    assert [c.text for c in chunk_blocks(blocks, len)] == ["Text."]


def test_a_bold_sentence_moves_to_the_text_below_it():
    blocks = [
        Block("paragraph", "One two three four five six.", 7),
        Block("paragraph", "Markets are competitive.", 7, heading=True),
        Block("paragraph", "A b c d e f g h i.", 8),  # with its heading, over the limit
    ]
    chunks = chunk_blocks(blocks, lambda text: len(text.split()), max_tokens=12)
    assert [[p.text for p in c.paragraphs] for c in chunks] == [
        ["One two three four five six."],
        ["Markets are competitive.", "A b c d e f g h i."],
    ]
