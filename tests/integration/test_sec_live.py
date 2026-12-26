"""Calls the real SEC servers. Run with: pytest -m live"""

import json

import pytest

from filingsiq.config import get_sec_user_agent, load_env_file
from filingsiq.sec.client import SecClient
from filingsiq.sec.download import download_filing
from filingsiq.sec.filings import APPLE_CIK, APPLE_TICKER, fetch_latest_10k


@pytest.mark.live
def test_downloads_apples_latest_10k(tmp_path):
    load_env_file()
    with SecClient(get_sec_user_agent()) as client:
        filing = fetch_latest_10k(client, APPLE_CIK)
        target = download_filing(client, filing, APPLE_TICKER, tmp_path)

    # No fixed dates or ids here: they change when Apple files its next 10-K.
    assert filing.company_name == "Apple Inc."
    assert filing.form == "10-K"
    assert filing.period_end < filing.filing_date
    metadata = json.loads((target / "metadata.json").read_text(encoding="utf-8"))
    html = (target / metadata["document_file"]).read_text(encoding="utf-8")
    assert "Apple Inc." in html
    assert "10-K" in html
