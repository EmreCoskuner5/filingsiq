"""Checks the sections of the real 10-Ks in data/raw. Skipped if there are none."""

import lxml.html
import pytest

from filingsiq.sec.filings import COMPANIES
from filingsiq.sec.sections import PAGE_HEADER, RAW_DIR, extract_sections, load_filing


def compact(text):
    """Remove whitespace, which the extraction is allowed to change."""
    return "".join(text.split())


def in_source(text, source):
    """True if the text is in the source, whole or as two parts around a page break."""
    if compact(text) in source:
        return True
    words = text.split()
    return any(
        compact(" ".join(words[:i])) in source and compact(" ".join(words[i:])) in source
        for i in range(1, len(words))
    )


@pytest.mark.parametrize("ticker", COMPANIES)
def test_sections_of_downloaded_filings(ticker):
    filing_dirs = [p.parent for p in RAW_DIR.glob(f"{ticker}/*/metadata.json")]
    if not filing_dirs:
        pytest.skip(f"no {ticker} filing in {RAW_DIR}")

    for filing_dir in filing_dirs:
        _, html = load_filing(filing_dir)
        source = compact(lxml.html.document_fromstring(html).body.text_content())
        sections = extract_sections(html)

        assert "adversely affect" in " ".join(b.text for b in sections["risk_factors"])
        assert any(b.kind == "table" for b in sections["mda"])
        assert sections["risk_factors"][-1].page <= sections["mda"][0].page
        for blocks in sections.values():
            assert sum(len(b.text.split()) for b in blocks) > 2_000
            pages = [b.page for b in blocks]
            assert pages == sorted(pages)
            for block in blocks:
                assert not PAGE_HEADER.fullmatch(block.text)
                if block.kind == "paragraph":
                    assert in_source(block.text, source), block.text
                else:
                    cells = block.text.replace("\n", " | ").split(" | ")
                    assert all(compact(cell) in source for cell in cells), block.text
