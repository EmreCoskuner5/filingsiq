"""Search the filings: python -m filingsiq.rag.search "QUESTION" [--ticker AAPL]"""

import argparse
from typing import get_args

from filingsiq.rag.embeddings import Embedder
from filingsiq.rag.index import INDEX_DIR, FilingIndex, FilingIndexError, Hit, Mode
from filingsiq.sec.filings import COMPANIES
from filingsiq.sec.sections import SECTIONS


def format_hit(rank: int, hit: Hit) -> str:
    """The source on the first line, then each paragraph after its page number."""
    lines = [
        f"[{rank}] {hit.ticker} 10-K for period ending {hit.period_end}, "
        f"{hit.section}",
        f"    {hit.source_url}",
    ]
    lines += [f"    p. {p.page}: {p.text}" for p in hit.paragraphs]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Search the indexed 10-K sections.")
    parser.add_argument("question", help="in English, like the filings")
    parser.add_argument("--ticker", type=str.upper, choices=list(COMPANIES))
    parser.add_argument("--section", choices=list(SECTIONS))
    parser.add_argument("--mode", choices=get_args(Mode), default="hybrid")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args(argv)
    if args.top_k < 1:
        parser.error("--top-k must be at least 1")
    try:
        hits = FilingIndex(INDEX_DIR, Embedder()).search(
            args.question,
            top_k=args.top_k,
            ticker=args.ticker,
            section=args.section,
            mode=args.mode,
        )
    except FilingIndexError as exc:
        raise SystemExit(str(exc)) from exc
    if not hits:
        raise SystemExit("No chunk shares a word with the question.")
    print("\n\n".join(format_hit(rank, hit) for rank, hit in enumerate(hits, start=1)))


if __name__ == "__main__":
    main()
