"""What a written answer is made of, independent of the model that writes it."""

import re
from dataclasses import dataclass

from filingsiq.rag.chunks import Paragraph
from filingsiq.rag.index import Hit

# "85.8" and "1,234", but not the digits of names such as "H20" and "10-K".
NUMBER = re.compile(r"(?<![\w.,-])\d+(?:,\d{3})*(?:\.\d+)?(?![\w]|-[A-Z])")


class AnswerError(RuntimeError):
    """The model returned no usable answer. Another question can still work."""


class LLMError(RuntimeError):
    """The model cannot be used at all, for example because Ollama is not running."""


@dataclass(frozen=True)
class Source:
    """One cited paragraph, taken from our index and not from the model's text."""

    hit: Hit
    paragraph: Paragraph


@dataclass(frozen=True)
class Statement:
    """One line of the answer, with the paragraphs cited for it."""

    text: str
    sources: tuple[Source, ...]

    @property
    def unsupported_numbers(self) -> list[str]:
        """Numbers of the statement that none of its cited paragraphs contains.

        The year of the filing's period is allowed, because it is in the title that
        the model sees.
        """
        allowed = {s.hit.period_end[:4] for s in self.sources}
        for source in self.sources:
            allowed.update(NUMBER.findall(source.paragraph.text))
        return [n for n in NUMBER.findall(self.text) if n not in allowed]


@dataclass(frozen=True)
class Answer:
    """An empty answer means that the passages do not answer the question."""

    statements: tuple[Statement, ...]
    model: str
    input_tokens: int
    output_tokens: int

    @property
    def found(self) -> bool:
        return bool(self.statements)


def passage_title(hit: Hit) -> str:
    return f"{hit.ticker} 10-K for period ending {hit.period_end}, {hit.section}"
