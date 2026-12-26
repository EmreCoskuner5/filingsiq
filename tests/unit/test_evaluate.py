import json
from pathlib import Path

import pytest

from filingsiq.rag.chunks import Paragraph
from filingsiq.rag.evaluate import DATASET, rank_of_evidence
from filingsiq.rag.index import Hit
from filingsiq.sec.sections import Block

EVIDENCE = [{"page": 8, "quote": "single-source partners"}]


def hit(text, page):
    return Hit(0.7, "AAPL", "mda", "1", "2026-09-26", "url", (Paragraph(text, page),))


def test_rank_is_the_first_hit_with_the_quote():
    hits = [hit("Other.", 8), hit("We use single-source partners.", 8)]
    assert rank_of_evidence(hits, EVIDENCE) == 2


def test_the_quote_must_be_on_its_page():
    assert rank_of_evidence([hit("We use single-source partners.", 9)], EVIDENCE) is None


def test_every_quote_is_in_the_filing():
    """The answers of the evaluation are real text. Skipped without the sections."""
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    for ticker, accession_number in dataset["filings"].items():
        path = Path("data/sections", ticker, accession_number, "sections.json")
        if not path.exists():
            pytest.skip(f"{path} does not exist")
        sections = json.loads(path.read_text(encoding="utf-8"))["sections"]
        blocks = [Block(**b) for section in sections.values() for b in section]
        for item in dataset["questions"]:
            if item["ticker"] == ticker:
                for evidence in item["evidence"]:
                    assert any(
                        b.kind == "paragraph"
                        and b.page == evidence["page"]
                        and evidence["quote"] in b.text
                        for b in blocks
                    ), evidence
