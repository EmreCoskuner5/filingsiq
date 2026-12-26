"""Measure search quality: python -m filingsiq.rag.evaluate"""

import json
from pathlib import Path
from typing import Any

from filingsiq.rag.embeddings import Embedder
from filingsiq.rag.index import INDEX_DIR, FilingIndex, FilingIndexError, Hit

DATASET = Path("evals/retrieval.json")
TOP_K = 5


def rank_of_evidence(hits: list[Hit], evidence: list[dict[str, Any]]) -> int | None:
    """Rank of the first hit with an evidence quote on its page, or None."""
    for rank, hit in enumerate(hits, start=1):
        for paragraph in hit.paragraphs:
            if any(
                paragraph.page == item["page"] and item["quote"] in paragraph.text
                for item in evidence
            ):
                return rank
    return None


def main() -> None:
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    index = FilingIndex(INDEX_DIR, Embedder())
    ranks = []
    for item in dataset["questions"]:
        ticker = item["ticker"]
        try:
            hits = index.search(item["question"], top_k=TOP_K, ticker=ticker)
        except FilingIndexError as exc:
            raise SystemExit(str(exc)) from exc
        # The quotes come from one filing each. Another filing needs new ones.
        if {hit.accession_number for hit in hits} != {dataset["filings"][ticker]}:
            raise SystemExit(f"{DATASET} was not written for the indexed {ticker} 10-K")
        rank = rank_of_evidence(hits, item["evidence"])
        ranks.append(rank)
        print(f"{f'rank {rank}' if rank else 'MISS':<7} {ticker}  {item['question']}")

    total = len(ranks)
    found = [rank for rank in ranks if rank]
    print(f"\nhit@1: {ranks.count(1)}/{total}")
    print(f"hit@{TOP_K}: {len(found)}/{total}")
    # Mean reciprocal rank: 1 if the evidence is always first, 0.5 if second...
    print(f"MRR@{TOP_K}: {sum(1 / rank for rank in found) / total:.2f}")


if __name__ == "__main__":
    main()
