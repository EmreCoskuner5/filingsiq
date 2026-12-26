from datetime import date

import pytest

from filingsiq.sec.filings import COMPANIES, FilingNotFoundError, select_latest_10k

APPLE_CIK = COMPANIES["AAPL"]


def make_submissions(*rows):
    """Build a feed in SEC's columnar shape. All values are invented."""
    columns = ["form", "accessionNumber", "filingDate", "reportDate", "primaryDocument"]
    recent = {name: [row[i] for row in rows] for i, name in enumerate(columns)}
    return {"name": "Test Corp", "filings": {"recent": recent}}


AMENDMENT = ("10-K/A", "0000000001-03-000009", "2003-03-01", "2002-12-31", "amended.htm")
FORM_4 = ("4", "0000000001-03-000008", "2003-02-20", "", "xsl/form4.xml")
OLD = ("10-K", "0000000001-02-000001", "2002-02-01", "2001-12-31", "old.htm")
LATEST = ("10-K", "0000000001-03-000002", "2003-02-01", "2002-12-31", "latest.htm")


def test_selects_latest_10k_and_ignores_other_forms():
    # OLD comes before LATEST, so the feed's order must not decide the result.
    submissions = make_submissions(AMENDMENT, FORM_4, OLD, LATEST)
    filing = select_latest_10k(submissions, APPLE_CIK)
    assert filing.accession_number == "0000000001-03-000002"
    assert filing.filing_date == date(2003, 2, 1)
    assert filing.period_end == date(2002, 12, 31)
    assert filing.document_url == (
        "https://www.sec.gov/Archives/edgar/data/320193/000000000103000002/latest.htm"
    )


def test_no_10k_raises():
    with pytest.raises(FilingNotFoundError):
        select_latest_10k(make_submissions(AMENDMENT, FORM_4), APPLE_CIK)


def test_misaligned_columns_raise():
    submissions = make_submissions(OLD, LATEST)
    submissions["filings"]["recent"]["reportDate"].pop()
    with pytest.raises(ValueError):
        select_latest_10k(submissions, APPLE_CIK)
