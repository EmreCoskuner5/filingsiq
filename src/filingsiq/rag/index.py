"""Build the search index: python -m filingsiq.rag.index [TICKER ...]"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import chromadb

from filingsiq.rag.chunks import Paragraph, chunk_blocks
from filingsiq.rag.embeddings import MODEL, REVISION, Embedder
from filingsiq.rag.ranking import bm25_ranking, fuse
from filingsiq.sec.cli import parse_args
from filingsiq.sec.sections import Block

SECTIONS_DIR = Path("data/sections")
INDEX_DIR = Path("data/index")
COLLECTION = "filings"
MODEL_ID = f"{MODEL}@{REVISION}"
# How many chunks each ranking contributes before they are combined.
CANDIDATES = 50

Mode = Literal["semantic", "keyword", "hybrid"]


class FilingIndexError(RuntimeError):
    """The index is missing, or was built with another model."""


class TextEmbedder(Protocol):
    """What the index needs from an embedder. Tests use a small fake one."""

    def count_tokens(self, text: str) -> int: ...
    def embed_passages(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, question: str) -> list[float]: ...


@dataclass(frozen=True)
class Hit:
    """A chunk found by a search, with everything needed to cite it."""

    ticker: str
    section: str
    accession_number: str
    period_end: str
    source_url: str
    paragraphs: tuple[Paragraph, ...]

    @property
    def text(self) -> str:
        return "\n".join(p.text for p in self.paragraphs)


class FilingIndex:
    """Chunks, their vectors and their source, stored on disk by ChromaDB."""

    def __init__(self, index_dir: Path, embedder: TextEmbedder) -> None:
        self._embedder = embedder
        index_dir.mkdir(parents=True, exist_ok=True)
        self._collection = chromadb.PersistentClient(index_dir).get_or_create_collection(
            COLLECTION,
            embedding_function=None,  # we compute the vectors ourselves
            configuration={"hnsw": {"space": "cosine"}},
            metadata={"model": MODEL_ID},
        )
        built_with = self._collection.metadata["model"]
        if built_with != MODEL_ID:
            raise FilingIndexError(
                f"{index_dir} was built with {built_with}. Delete it and rebuild."
            )

    def replace_ticker(self, ticker: str, documents: list[dict[str, Any]]) -> int:
        """Index the sections.json documents of a company, and return the chunk count.

        Everything indexed before for this company is replaced.
        """
        ids, texts, metadatas = [], [], []
        for document in documents:
            for section, raw_blocks in document["sections"].items():
                blocks = [Block(**block) for block in raw_blocks]
                chunks = chunk_blocks(blocks, self._embedder.count_tokens)
                for number, chunk in enumerate(chunks):
                    ids.append(f"{document['accession_number']}:{section}:{number}")
                    texts.append(chunk.text)
                    metadatas.append(
                        {
                            "ticker": ticker,
                            "section": section,
                            "accession_number": document["accession_number"],
                            "period_end": document["period_end"],
                            "source_url": document["source_url"],
                            # One page per line of the text.
                            "pages": [p.page for p in chunk.paragraphs],
                        }
                    )
        # Embed first: if it fails, the old index is still there.
        vectors = self._embedder.embed_passages(texts)
        self._collection.delete(where={"ticker": ticker})
        self._collection.add(
            ids=ids, documents=texts, embeddings=vectors, metadatas=metadatas
        )
        return len(ids)

    def search(
        self,
        question: str,
        *,
        top_k: int = 5,
        ticker: str | None = None,
        section: str | None = None,
        mode: Mode = "hybrid",
    ) -> list[Hit]:
        """Return the best chunks, best first, even if none answers the question.

        "semantic" compares meaning, "keyword" compares words (BM25), and "hybrid"
        combines both rankings.
        """
        filters = [
            {key: value}
            for key, value in (("ticker", ticker), ("section", section))
            if value
        ]
        where = {"$and": filters} if len(filters) > 1 else (filters or [None])[0]
        # A few hundred chunks: reading them all for each search is fast enough.
        stored = self._collection.get(where=where)
        if not stored["ids"]:
            raise FilingIndexError(
                f"Nothing indexed for {ticker or 'any company'}. "
                "Run first: python -m filingsiq.rag.index"
            )
        texts = dict(zip(stored["ids"], stored["documents"], strict=True))
        metadatas = dict(zip(stored["ids"], stored["metadatas"], strict=True))

        candidates = max(top_k, CANDIDATES)
        rankings = []
        if mode != "keyword":
            result = self._collection.query(
                query_embeddings=[self._embedder.embed_query(question)],
                n_results=candidates,
                where=where,
            )
            rankings.append(result["ids"][0])
        if mode != "semantic":
            rankings.append(bm25_ranking(question, texts)[:candidates])
        return [_to_hit(texts[id_], metadatas[id_]) for id_ in fuse(rankings)[:top_k]]


def _to_hit(text: str, metadata: dict[str, Any]) -> Hit:
    source = {key: value for key, value in metadata.items() if key != "pages"}
    paragraphs = tuple(
        Paragraph(line, page)
        for line, page in zip(text.split("\n"), metadata["pages"], strict=True)
    )
    return Hit(paragraphs=paragraphs, **source)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(
        "Index the extracted 10-K sections for search.", INDEX_DIR, argv
    )
    index = FilingIndex(args.output_dir, Embedder())
    for ticker in args.tickers:
        paths = sorted(SECTIONS_DIR.glob(f"{ticker}/*/sections.json"))
        if not paths:
            raise SystemExit(
                f"No {ticker} sections in {SECTIONS_DIR}. "
                f"Run first: python -m filingsiq.sec.sections {ticker}"
            )
        documents = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
        print(f"{ticker}: indexed {index.replace_ticker(ticker, documents)} chunks")


if __name__ == "__main__":
    main()
