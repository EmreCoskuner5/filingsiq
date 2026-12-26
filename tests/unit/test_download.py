import hashlib
import json

import httpx

from filingsiq.sec.client import SecClient
from filingsiq.sec.download import download_filing
from filingsiq.sec.filings import APPLE_CIK, fetch_latest_10k

HTML = "<html>Test filing \u2019</html>".encode()
SUBMISSIONS = {
    "name": "Test Corp",
    "filings": {
        "recent": {
            "form": ["10-K"],
            "accessionNumber": ["0000000001-03-000002"],
            "filingDate": ["2003-02-01"],
            "reportDate": ["2002-12-31"],
            "primaryDocument": ["test.htm"],
        }
    },
}
DOCUMENT_URL = "https://www.sec.gov/Archives/edgar/data/320193/000000000103000002/test.htm"


def test_finds_and_saves_filing(tmp_path):
    responses = {
        "https://data.sec.gov/submissions/CIK0000320193.json": httpx.Response(
            200, json=SUBMISSIONS
        ),
        DOCUMENT_URL: httpx.Response(200, content=HTML),
    }
    transport = httpx.MockTransport(lambda request: responses[str(request.url)])

    with SecClient("Test test@test.invalid", transport=transport) as client:
        filing = fetch_latest_10k(client, APPLE_CIK)
        target = download_filing(client, filing, "AAPL", tmp_path)

    assert target == tmp_path / "AAPL" / "0000000001-03-000002"
    assert (target / "test.htm").read_bytes() == HTML
    metadata = json.loads((target / "metadata.json").read_text(encoding="utf-8"))
    assert metadata.pop("downloaded_at").endswith("+00:00")
    assert metadata == {
        "ticker": "AAPL",
        "cik": "0000320193",
        "company_name": "Test Corp",
        "form": "10-K",
        "accession_number": "0000000001-03-000002",
        "filing_date": "2003-02-01",
        "period_start": None,
        "period_end": "2002-12-31",
        "source_url": DOCUMENT_URL,
        "document_file": "test.htm",
        "sha256": hashlib.sha256(HTML).hexdigest(),
        "size_bytes": len(HTML),
    }
