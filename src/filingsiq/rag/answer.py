"""Answer with sources: python -m filingsiq.rag.answer "QUESTION" [--ticker AAPL]"""

import argparse

from filingsiq.config import ConfigError, get_llm_model, get_ollama_url, load_env_file
from filingsiq.rag.embeddings import Embedder
from filingsiq.rag.index import INDEX_DIR, FilingIndex, FilingIndexError
from filingsiq.rag.ollama import OllamaWriter
from filingsiq.rag.statements import (
    Answer,
    AnswerError,
    LLMError,
    Source,
    passage_title,
)
from filingsiq.sec.filings import COMPANIES

# More than a person would read: search ranks some needed passages far down, and the
# model can skip the rest. The README has the numbers.
TOP_K = 20


def format_answer(answer: Answer) -> str:
    """The statements with source numbers and warnings, then the sources in full."""
    if not answer.found:
        return "Not found: the retrieved passages do not answer this question."
    numbers: dict[Source, int] = {}
    lines = []
    for statement in answer.statements:
        marks = [numbers.setdefault(s, len(numbers) + 1) for s in statement.sources]
        line = statement.text + "".join(f" [{mark}]" for mark in marks)
        if not marks:
            line += " (WARNING: no source)"
        elif unsupported := statement.unsupported_numbers:
            line += f" (WARNING: not in the source: {', '.join(unsupported)})"
        lines.append(line)
    if numbers:
        lines += ["", "Sources"]
    for source, number in numbers.items():
        hit = source.hit
        lines += [
            f"[{number}] {passage_title(hit)}, p. {source.paragraph.page}",
            f"    {hit.source_url}",
            f"    {source.paragraph.text}",
        ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Answer a question from the indexed 10-K sections, with sources."
    )
    parser.add_argument("question", help="in English, like the filings")
    parser.add_argument("--ticker", type=str.upper, choices=list(COMPANIES))
    parser.add_argument("--top-k", type=int, default=TOP_K, help="chunks to read")
    args = parser.parse_args(argv)
    if args.top_k < 1:
        parser.error("--top-k must be at least 1")
    load_env_file()
    try:
        writer = OllamaWriter(get_llm_model(), get_ollama_url())
        hits = FilingIndex(INDEX_DIR, Embedder()).search(
            args.question, top_k=args.top_k, ticker=args.ticker
        )
        answer = writer.answer(args.question, hits)
    except (ConfigError, FilingIndexError, AnswerError, LLMError) as exc:
        raise SystemExit(str(exc)) from exc
    print(format_answer(answer))
    print(
        f"\n{answer.model}: {answer.input_tokens:,} input and "
        f"{answer.output_tokens:,} output tokens"
    )


if __name__ == "__main__":
    main()
