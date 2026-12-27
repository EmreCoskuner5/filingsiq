"""Measure search quality: python -m filingsiq.rag.evaluate"""

import json
from pathlib import Path
from typing import Any, get_args

from filingsiq.rag.chunks import Paragraph
from filingsiq.rag.embeddings import Embedder
from filingsiq.rag.index import INDEX_DIR, FilingIndex, FilingIndexError, Hit, Mode

DATASET = Path("evals/retrieval.json")
TOP_K = 5


def has_evidence(paragraph: Paragraph, evidence: list[dict[str, Any]]) -> bool:
    """True if the paragraph contains one of the quotes, on the quote's page."""
    return any(
        paragraph.page == item["page"] and item["quote"] in paragraph.text
        for item in evidence
    )


def rank_of_evidence(hits: list[Hit], evidence: list[dict[str, Any]]) -> int | None:
    """Rank of the first hit with an evidence quote on its page, or None."""
    for rank, hit in enumerate(hits, start=1):
        if any(has_evidence(paragraph, evidence) for paragraph in hit.paragraphs):
            return rank
    return None


def main() -> None:
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    index = FilingIndex(INDEX_DIR, Embedder())
    modes = get_args(Mode)
    ranks: dict[Mode, list[int | None]] = {mode: [] for mode in modes}
    print(f"Rank of the first result with the evidence, - if not in the top {TOP_K}\n")
    print("  ".join(modes))
    for item in dataset["questions"]:
        ticker = item["ticker"]
        for mode in modes:
            try:
                hits = index.search(
                    item["question"], top_k=TOP_K, ticker=ticker, mode=mode
                )
            except FilingIndexError as exc:
                raise SystemExit(str(exc)) from exc
            # The quotes come from one filing each. Another filing needs new ones.
            if any(h.accession_number != dataset["filings"][ticker] for h in hits):
                raise SystemExit(
                    f"{DATASET} was not written for the indexed {ticker} 10-K"
                )
            ranks[mode].append(rank_of_evidence(hits, item["evidence"]))
        row = "  ".join(f"{ranks[mode][-1] or '-':>{len(mode)}}" for mode in modes)
        print(f"{row}  {ticker}  {item['question']}")

    print()
    for mode in modes:
        total = len(ranks[mode])
        found = [rank for rank in ranks[mode] if rank]
        # Mean reciprocal rank: 1 if the evidence is always first, 0.5 if second...
        mrr = sum(1 / rank for rank in found) / total
        print(
            f"{mode:<8}  hit@1 {found.count(1)}/{total}  "
            f"hit@{TOP_K} {len(found)}/{total}  MRR@{TOP_K} {mrr:.2f}"
        )


if __name__ == "__main__":
    main()
