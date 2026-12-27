import hashlib
import json

import pytest

from filingsiq.sec.sections import (
    Block,
    SectionError,
    extract_sections,
    load_filing,
    main,
)

BREAK = '<hr style="page-break-after: always">'
MDA = (
    "Management’s Discussion and Analysis of Financial Condition "
    "and Results of Operations"
)
CONTENTS = "<table><tr><td>Item 1A.</td><td>Risk Factors</td><td>2</td></tr></table>"


def filing(risk_factors="<p>A risk.</p>", mda="<p>A result.</p>"):
    """A small 10-K: contents on page 1, Risk Factors from 2, MD&A on 8."""
    return f"""<html><body>
        <div style="display: none">Hidden XBRL data</div>
        {CONTENTS}<p>1</p>{BREAK}
        <p>Item 1A.&nbsp;&nbsp; Risk Factors</p>{risk_factors}
        <p>ITEM 1B. UNRESOLVED STAFF COMMENTS</p><p>None.</p><p>7</p>{BREAK}
        <p>Item 7. {MDA}</p>{mda}
        <p>Item 7A. Quantitative and Qualitative Disclosures about Market Risk</p>
        <p>8</p>{BREAK}
    </body></html>""".encode()


def risk_factors(html):
    return extract_sections(filing(risk_factors=html))["risk_factors"]


def test_returns_only_the_text_between_the_headings():
    assert extract_sections(filing()) == {
        "risk_factors": [Block("paragraph", "A risk.", 7)],
        "mda": [Block("paragraph", "A result.", 8)],
    }


@pytest.mark.parametrize(
    ("footer", "header"),
    [
        ("<div>2</div>", "<div><a href='#toc'>Table of Contents</a></div>"),
        ("<p>2</p>", "<p>PART I</p><p>Item 1A</p>"),
        ("<div>Apple Inc. | 2026 Form 10-K | 2</div>", ""),
    ],
    ids=["nvidia", "microsoft", "apple"],
)
def test_page_furniture_becomes_a_page_number(footer, header):
    assert risk_factors(f"<p>First.</p>{footer}{BREAK}{header}<p>Second.</p>") == [
        Block("paragraph", "First.", 2),
        Block("paragraph", "Second.", 7),
    ]


def test_numbers_and_item_references_inside_a_page_are_kept():
    html = "<p>Before.</p><p>2026</p><p>12</p><p>Item 7</p><p>After.</p>"
    assert [b.text for b in risk_factors(html)] == [
        "Before.", "2026", "12", "Item 7", "After.",
    ]


def test_joins_a_paragraph_split_by_page_breaks():
    html = (
        f"<p>We depend on</p><p>2</p>{BREAK}<p>suppliers in</p><p>3</p>{BREAK}"
        "<p>Asia.</p><p>Next.</p>"
    )
    assert risk_factors(html) == [
        Block("paragraph", "We depend on suppliers in Asia.", 2),
        Block("paragraph", "Next.", 7),
    ]


@pytest.mark.parametrize("ending", ["done.", "including:", "“done.”", "(done.)"])
def test_does_not_join_complete_paragraphs(ending):
    blocks = risk_factors(f"<p>{ending}</p><p>2</p>{BREAK}<p>Next.</p>")
    assert [b.text for b in blocks] == [ending, "Next."]


def test_does_not_join_a_heading_with_its_text_on_the_same_page():
    blocks = risk_factors("<p>General Risks</p><p>Our stock is volatile.</p>")
    assert [b.text for b in blocks] == ["General Risks", "Our stock is volatile."]


@pytest.mark.parametrize(
    "html",
    ["<div>•Supply risk.</div>", "<div><span>•</span><p>Supply risk.</p></div>"],
    ids=["same-element", "microsoft"],
)
def test_bullets_stay_with_their_text(html):
    assert [b.text for b in risk_factors(html)] == ["• Supply risk."]


def test_inline_markup_does_not_split_words_but_line_breaks_do():
    blocks = risk_factors("<p><b>Ri</b>sk\n one<br>two<!-- note --></p>")
    assert [b.text for b in blocks] == ["Risk one two"]


def test_tables_are_separate_blocks_with_symbols_rejoined():
    table = """<table>
        <tr><td></td><td>2026</td><td><p>Percentage</p><p>Change</p></td></tr>
        <tr><td>Revenue</td><td>$</td><td>1,234</td><td>5</td><td>%</td></tr>
        <tr><td>Loss</td><td>$</td><td>(12</td><td>)</td><td>(4</td><td>)%</td></tr>
    </table>"""
    html = f"<p>Results:</p>{table}<p>Text.</p>"
    assert extract_sections(filing(mda=html))["mda"] == [
        Block("paragraph", "Results:", 8),
        Block(
            "table",
            "2026 | Percentage Change\nRevenue | $1,234 | 5%\nLoss | $(12) | (4)%",
            8,
        ),
        Block("paragraph", "Text.", 8),
    ]


@pytest.mark.parametrize(
    ("html", "message"),
    [
        (filing().replace(b"Risk Factors</p>", b"Risks</p>"), "found 0"),
        (filing("<p>Item 1A. Risk Factors</p>"), "found 2"),
        (filing(""), "risk_factors is empty"),
        (filing(f"<p>No footer.</p>{BREAK}<p>Text.</p>"), "without a page number"),
    ],
    ids=["missing-heading", "duplicate-heading", "empty", "no-page-number"],
)
def test_uncertain_sections_raise_an_error(html, message):
    with pytest.raises(SectionError, match=message):
        extract_sections(html)


METADATA = {
    "ticker": "AAPL",
    "cik": "0000320193",
    "company_name": "Test Corp",
    "form": "10-K",
    "accession_number": "0000000001-03-000002",
    "filing_date": "2003-02-01",
    "period_end": "2002-12-31",
    "source_url": "https://www.sec.gov/test.htm",
    "sha256": hashlib.sha256(filing()).hexdigest(),
}


def save_filing(root, html):
    target = root / "data/raw/AAPL" / METADATA["accession_number"]
    target.mkdir(parents=True)
    (target / "test.htm").write_bytes(html)
    metadata = METADATA | {"document_file": "test.htm", "period_start": None}
    (target / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    return target


def test_command_saves_sections_with_their_source(monkeypatch, tmp_path):
    save_filing(tmp_path, filing())
    monkeypatch.chdir(tmp_path)
    main(["aapl"])

    path = tmp_path / "data/sections/AAPL/0000000001-03-000002/sections.json"
    assert json.loads(path.read_text(encoding="utf-8")) == METADATA | {
        "sections": {
            name: [{"kind": "paragraph", "text": text, "page": page, "heading": False}]
            for name, text, page in (
                ("risk_factors", "A risk.", 7),
                ("mda", "A result.", 8),
            )
        }
    }


def test_command_explains_how_to_get_a_missing_filing(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="filingsiq.sec.download AAPL"):
        main(["AAPL"])


def test_changed_html_is_rejected(tmp_path):
    target = save_filing(tmp_path, filing(risk_factors="<p>Edited.</p>"))
    with pytest.raises(SectionError, match="SHA-256"):
        load_filing(target)


@pytest.mark.parametrize(
    ("html", "heading"),
    [
        ('<p><span style="font-weight: 700">A risk.</span></p>', True),
        ('<p style="font-weight:bold"><i>A</i> risk.</p>', True),
        ("<p><b>A risk.</b> </p>", True),
        ('<p><b>A risk.</b> <span style="font-weight:400">Text.</span></p>', False),
        ('<p style="font-weight:700"><span style="font-weight:400">A.</span></p>', False),
        ("<p>Text.</p>", False),
    ],
)
def test_a_paragraph_entirely_in_bold_is_a_heading(html, heading):
    assert [b.heading for b in risk_factors(html)] == [heading]
