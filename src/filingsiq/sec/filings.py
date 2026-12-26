"""Find a company's latest 10-K in the SEC submissions feed."""

from dataclasses import dataclass
from datetime import date
from typing import Any

from filingsiq.sec.client import SecClient

# Supported companies: ticker -> CIK, the SEC's permanent company identifier.
COMPANIES = {
    "AAPL": "0000320193",
    "MSFT": "0000789019",
    "NVDA": "0001045810",
}


class FilingNotFoundError(LookupError):
    """The submissions feed contains no matching filing."""


@dataclass(frozen=True)
class Filing:
    cik: str  # 10 digits, zero-padded
    company_name: str
    form: str
    accession_number: str  # unique filing id, e.g. 0000320193-25-000079
    filing_date: date
    period_end: date
    primary_document: str

    @property
    def document_url(self) -> str:
        # Archive paths use the CIK without zero padding and the accession
        # number without dashes.
        accession = self.accession_number.replace("-", "")
        return (
            "https://www.sec.gov/Archives/edgar/data/"
            f"{int(self.cik)}/{accession}/{self.primary_document}"
        )


def fetch_latest_10k(client: SecClient, cik: str) -> Filing:
    response = client.get(f"https://data.sec.gov/submissions/CIK{cik}.json")
    return select_latest_10k(response.json(), cik)


def select_latest_10k(submissions: dict[str, Any], cik: str) -> Filing:
    """Pick the most recently filed 10-K. Amendments (10-K/A) are excluded.

    The feed is columnar: `form[i]`, `filingDate[i]` and so on describe the
    same filing. `strict=True` fails loudly if the columns ever misalign,
    instead of pairing a filing with another filing's dates.
    """
    recent = submissions["filings"]["recent"]
    rows = zip(
        recent["form"],
        recent["accessionNumber"],
        recent["filingDate"],
        recent["reportDate"],
        recent["primaryDocument"],
        strict=True,
    )
    filings = [
        Filing(
            cik=cik,
            company_name=submissions["name"],
            form=form,
            accession_number=accession_number,
            filing_date=date.fromisoformat(filing_date),
            period_end=date.fromisoformat(report_date),
            primary_document=primary_document,
        )
        for form, accession_number, filing_date, report_date, primary_document in rows
        if form == "10-K"
    ]
    if not filings:
        raise FilingNotFoundError(f"No 10-K among the recent filings of CIK {cik}")
    return max(filings, key=lambda filing: filing.filing_date)
