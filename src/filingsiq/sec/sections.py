"""Extract 10-K sections as text: python -m filingsiq.sec.sections [TICKER ...]"""

import hashlib
import json
import re
from dataclasses import asdict, dataclass, replace
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal

import lxml.html

from filingsiq.sec.cli import parse_args

RAW_DIR = Path("data/raw")

# Section -> its heading, and the heading of the next Item, where it ends.
SECTIONS = {
    "risk_factors": (
        "Item 1A. Risk Factors",
        "Item 1B. Unresolved Staff Comments",
    ),
    "mda": (
        "Item 7. Management's Discussion and Analysis of Financial Condition "
        "and Results of Operations",
        "Item 7A. Quantitative and Qualitative Disclosures About Market Risk",
    ),
}

BLOCK_TAGS = {"div", "p", "ul", "ol", "li", "h1", "h2", "h3", "h4", "h5", "h6"}
# The last line of a page: "12", or "Apple Inc. | 2026 Form 10-K | 12".
PAGE_FOOTER = re.compile(r"(?:.*\| )?(\d{1,3})")
# Lines repeated at the top of pages: "Table of Contents", "PART I", "Item 1B, 1C".
PAGE_HEADER = re.compile(
    r"Table of Contents|PART [IV]+|Item \d+[A-C]?(?:, \d+[A-C]?)*"
)
FONT_WEIGHT = re.compile(r"font-weight:(\w+)")
SENTENCE_END = re.compile(r"[.:;?!][\"”’)]*$")


class SectionError(ValueError):
    """A section cannot be located with certainty. We never guess its limits."""


@dataclass(frozen=True)
class Block:
    kind: Literal["paragraph", "table"]
    text: str
    page: int | None = None  # as printed in the filing; where the block starts
    heading: bool = False  # a paragraph printed entirely in bold


def extract_sections(html: bytes) -> dict[str, list[Block]]:
    """Return the blocks of each section in SECTIONS, without its heading."""
    blocks = [block for page in _read_pages(html) for block in _number_page(page)]
    return {
        name: _join_split_paragraphs(_slice_section(blocks, name)) for name in SECTIONS
    }


def _read_pages(html: bytes) -> list[list[Block]]:
    """Flatten the HTML tree into blocks, split where the filing breaks a page."""
    pages: list[list[Block]] = [[]]
    # Text collected since the last block boundary, and whether it is bold.
    inline: list[tuple[str, bool]] = []

    def flush() -> None:
        text = _clean("".join(part for part, _ in inline))
        heading = all(bold for part, bold in inline if part.strip())
        # Microsoft puts a bullet in its own element, before the paragraph.
        if text == "•":
            return
        inline.clear()
        if text:
            text = re.sub(r"^•\s*", "• ", text)
            pages[-1].append(Block("paragraph", text, heading=heading))

    def visit(element: lxml.html.HtmlElement, bold: bool = False) -> None:
        if not isinstance(element.tag, str):  # a comment
            return
        style = element.get("style", "").replace(" ", "")
        if "display:none" in style:  # XBRL data that a reader never sees
            return
        if weight := FONT_WEIGHT.search(style):  # otherwise inherited
            bold = weight[1] in ("bold", "bolder") or (
                weight[1].isdigit() and int(weight[1]) >= 600
            )
        elif element.tag in ("b", "strong"):
            bold = True
        if element.tag == "table":
            flush()
            if text := _table_text(element):
                pages[-1].append(Block("table", text))
            return
        if element.tag == "hr" and "page-break-after:always" in style:
            flush()
            pages.append([])
            return
        if element.tag == "br":
            inline.append((" ", bold))
        is_block = element.tag in BLOCK_TAGS
        if is_block:
            flush()
        inline.append((element.text or "", bold))
        for child in element:
            visit(child, bold)
            inline.append((child.tail or "", bold))
        if is_block:
            flush()

    # Without an explicit encoding, lxml may read UTF-8 bytes as Latin-1.
    parser = lxml.html.HTMLParser(encoding="utf-8")
    visit(lxml.html.document_fromstring(html, parser=parser).body)
    flush()
    return pages


def _clean(text: str) -> str:
    """Collapse whitespace. split() also covers the non-breaking space."""
    return " ".join(text.split())


def _table_text(table: lxml.html.HtmlElement) -> str:
    """One line per row, cells separated by " | ". Empty cells are dropped."""
    lines = []
    for row in table.iter("tr"):
        line = " | ".join(
            text for cell in row.iter("td", "th") if (text := _clean(_cell_text(cell)))
        )
        # Filings put "$", ")" and "%" in cells of their own: rejoin "$ | 5 | %".
        line = re.sub(r"(^|\| )(\(?\$) \| ", r"\1\2", line)
        line = re.sub(r" \| (\)?%|\))(?= \||$)", r"\1", line)
        if line:
            lines.append(line)
    return "\n".join(lines)


def _cell_text(cell: lxml.html.HtmlElement) -> str:
    """Cell text with a space at line breaks, so that words do not run together."""
    parts = []
    for element in cell.iter():
        if element is not cell and element.tag in BLOCK_TAGS | {"br"}:
            parts.append(" ")
        if isinstance(element.tag, str):
            parts.append(element.text or "")
        if element is not cell:
            parts.append(element.tail or "")
    return "".join(parts)


def _number_page(page: list[Block]) -> list[Block]:
    """Move the page number from the footer into the blocks, and drop headers."""
    number = None
    if page and page[-1].kind == "paragraph":
        if footer := PAGE_FOOTER.fullmatch(page[-1].text):
            number = int(footer[1])
            page = page[:-1]
    start = 0
    while start < len(page) and PAGE_HEADER.fullmatch(page[start].text):
        start += 1
    return [replace(block, page=number) for block in page[start:]]


def _slice_section(blocks: list[Block], name: str) -> list[Block]:
    start, end = (_find_heading(blocks, heading) for heading in SECTIONS[name])
    section = blocks[start + 1 : end]
    if not section:
        raise SectionError(f"{name} is empty, or ends before it starts")
    if any(block.page is None for block in section):
        raise SectionError(f"{name} has a page without a page number")
    return section


def _find_heading(blocks: list[Block], heading: str) -> int:
    """Index of the only paragraph that is exactly this heading.

    The table of contents repeats the headings, but inside a table.
    """
    matches = [
        index
        for index, block in enumerate(blocks)
        if block.kind == "paragraph" and _fold(block.text) == _fold(heading)
    ]
    if len(matches) != 1:
        raise SectionError(f"expected one heading {heading!r}, found {len(matches)}")
    return matches[0]


def _fold(text: str) -> str:
    """Ignore case and apostrophe style, which differ between companies."""
    return text.replace("’", "'").casefold()


def _join_split_paragraphs(section: list[Block]) -> list[Block]:
    """Rejoin paragraphs that a page break cut in the middle of a sentence."""
    joined = section[:1]
    for previous, block in pairwise(section):
        if (
            previous.page != block.page
            and previous.kind == block.kind == "paragraph"
            and not SENTENCE_END.search(previous.text)
        ):
            joined[-1] = replace(
                joined[-1],
                text=f"{joined[-1].text} {block.text}",
                heading=joined[-1].heading and block.heading,
            )
        else:
            joined.append(block)
    return joined


def load_filing(filing_dir: Path) -> tuple[dict[str, Any], bytes]:
    """Read a downloaded filing, and check that the HTML is still the original."""
    metadata = json.loads((filing_dir / "metadata.json").read_text(encoding="utf-8"))
    html = (filing_dir / metadata["document_file"]).read_bytes()
    if hashlib.sha256(html).hexdigest() != metadata["sha256"]:
        raise SectionError(f"{filing_dir}: the HTML does not match its SHA-256 hash")
    return metadata, html


def save_sections(
    sections: dict[str, list[Block]], metadata: dict[str, Any], output_dir: Path
) -> Path:
    """Write the sections and their source filing to sections.json."""
    path = (
        output_dir / metadata["ticker"] / metadata["accession_number"] / "sections.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    source_keys = (
        "ticker", "cik", "company_name", "form", "accession_number",
        "filing_date", "period_end", "source_url", "sha256",
    )
    document = {key: metadata[key] for key in source_keys}
    document["sections"] = {
        name: [asdict(block) for block in blocks] for name, blocks in sections.items()
    }
    path.write_text(
        json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return path


def main(argv: list[str] | None = None) -> None:
    args = parse_args(
        "Extract Risk Factors and MD&A from the downloaded 10-K filings.",
        Path("data/sections"),
        argv,
    )
    for ticker in args.tickers:
        filing_dirs = sorted(p.parent for p in RAW_DIR.glob(f"{ticker}/*/metadata.json"))
        if not filing_dirs:
            raise SystemExit(
                f"No {ticker} filing in {RAW_DIR}. "
                f"Run first: python -m filingsiq.sec.download {ticker}"
            )
        for filing_dir in filing_dirs:
            metadata, html = load_filing(filing_dir)
            sections = extract_sections(html)
            path = save_sections(sections, metadata, args.output_dir)
            print(f"{ticker}: saved {path}")
            for name, blocks in sections.items():
                words = sum(len(b.text.split()) for b in blocks if b.kind == "paragraph")
                tables = sum(b.kind == "table" for b in blocks)
                print(
                    f"  {name}: pages {blocks[0].page}-{blocks[-1].page}, "
                    f"{words:,} words, {tables} tables"
                )


if __name__ == "__main__":
    main()
