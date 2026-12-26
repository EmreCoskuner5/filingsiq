"""Calls the real SEC servers. Run with: pytest -m live"""

import json

import pytest

from filingsiq.config import get_sec_user_agent, load_env_file
from filingsiq.sec.client import SecClient
from filingsiq.sec.download import download_filing
from filingsiq.sec.facts import CONCEPTS, fetch_annual_facts
from filingsiq.sec.filings import COMPANIES, fetch_latest_10k


@pytest.mark.live
@pytest.mark.parametrize(
    ("ticker", "name"), [("AAPL", "apple"), ("MSFT", "microsoft"), ("NVDA", "nvidia")]
)
def test_downloads_latest_10k(tmp_path, ticker, name):
    load_env_file()
    with SecClient(get_sec_user_agent()) as client:
        filing = fetch_latest_10k(client, COMPANIES[ticker])
        target = download_filing(client, filing, ticker, tmp_path)

    # No fixed dates or ids here: they change when a company files its next 10-K.
    assert name in filing.company_name.lower()
    assert filing.form == "10-K"
    assert filing.period_end < filing.filing_date
    metadata = json.loads((target / "metadata.json").read_text(encoding="utf-8"))
    html = (target / metadata["document_file"]).read_text(encoding="utf-8")
    assert name in html.lower()
    assert "10-K" in html


@pytest.mark.live
@pytest.mark.parametrize("ticker", COMPANIES)
def test_extracts_annual_facts(ticker):
    load_env_file()
    with SecClient(get_sec_user_agent()) as client:
        filing = fetch_latest_10k(client, COMPANIES[ticker])
        facts = fetch_annual_facts(client, filing)

    # Missing or conflicting figures would already have raised FactsError.
    assert len(facts) == 3 * len(CONCEPTS)
    latest = {f.metric: f.value for f in facts if f.period_end == filing.period_end}
    assert latest["revenue"] > latest["operating_income"]
    assert latest["revenue"] > latest["net_income"]
