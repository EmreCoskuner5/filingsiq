"""Group the paragraphs of a section into chunks: the units that are searched."""

import re
from collections.abc import Callable
from dataclasses import dataclass

from filingsiq.sec.sections import Block

# The embedding model reads at most 512 tokens. Smaller chunks keep one topic each.
MAX_TOKENS = 350

SENTENCE_BREAK = re.compile(r"(?<=[.;?!])\s+(?=[A-Z•“(])")


@dataclass(frozen=True)
class Paragraph:
    text: str
    page: int  # as printed in the filing; where the paragraph starts


@dataclass(frozen=True)
class Chunk:
    paragraphs: tuple[Paragraph, ...]

    @property
    def text(self) -> str:
        return "\n".join(p.text for p in self.paragraphs)


def chunk_blocks(
    blocks: list[Block],
    count_tokens: Callable[[str], int],
    max_tokens: int = MAX_TOKENS,
) -> list[Chunk]:
    """Pack consecutive paragraphs into chunks of at most `max_tokens`.

    Tables are left out: their columns can shift, so they must not be quoted.
    Only a single sentence longer than the limit makes a larger chunk.
    """
    paragraphs = [
        Paragraph(part, block.page)
        for block in blocks
        if block.kind == "paragraph"
        for part in _split_long(block.text, count_tokens, max_tokens)
    ]
    chunks: list[Chunk] = []
    current: list[Paragraph] = []
    size = 0
    for paragraph in paragraphs:
        tokens = count_tokens(paragraph.text)
        if current and size + tokens > max_tokens:
            # A heading belongs with the text below it, not at the end of a chunk.
            headings: list[Paragraph] = []
            while current and _is_heading(current[-1].text):
                headings.insert(0, current.pop())
            if current:
                chunks.append(Chunk(tuple(current)))
            current = headings
            size = sum(count_tokens(p.text) for p in current)
            if current and size + tokens > max_tokens:
                chunks.append(Chunk(tuple(current)))
                current, size = [], 0
        current.append(paragraph)
        size += tokens
    if current:
        chunks.append(Chunk(tuple(current)))
    return chunks


def _split_long(
    text: str, count_tokens: Callable[[str], int], max_tokens: int
) -> list[str]:
    """Split a paragraph over the limit between sentences, never inside one."""
    if count_tokens(text) <= max_tokens:
        return [text]
    parts: list[str] = []
    for sentence in SENTENCE_BREAK.split(text):
        if parts and count_tokens(f"{parts[-1]} {sentence}") <= max_tokens:
            parts[-1] += f" {sentence}"
        else:
            parts.append(sentence)
    return parts


def _is_heading(text: str) -> bool:
    """A short line without final punctuation. Bullets are content, not headings."""
    return len(text.split()) <= 15 and not text.startswith("•") and text[-1] not in ".:;?!"
