import hashlib
import json

import httpx
import pytest

from filingsiq.sec import download
from filingsiq.sec.client import SecClient
from filingsiq.sec.download import download_filing, main
from filingsiq.sec.filings import COMPANIES, fetch_latest_10k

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
        filing = fetch_latest_10k(client, COMPANIES["AAPL"])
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


@pytest.mark.parametrize(
    ("argv", "expected"),
    [([], ["AAPL", "MSFT", "NVDA"]), (["msft"], ["MSFT"])],
    ids=["default-all", "one-lowercase"],
)
def test_command_downloads_requested_companies(monkeypatch, tmp_path, argv, expected):
    def handler(request):
        if request.url.host == "data.sec.gov":
            return httpx.Response(200, json=SUBMISSIONS)
        return httpx.Response(200, content=HTML)

    def fake_client(user_agent):
        transport = httpx.MockTransport(handler)
        return SecClient(user_agent, transport=transport, sleep=lambda seconds: None)

    monkeypatch.setenv("SEC_USER_AGENT", "Test test@test.invalid")
    monkeypatch.setattr(download, "SecClient", fake_client)
    main([*argv, "--output-dir", str(tmp_path)])

    assert sorted(path.name for path in tmp_path.iterdir()) == expected
    for ticker in expected:
        metadata_path = next((tmp_path / ticker).glob("*/metadata.json"))
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        assert (metadata["ticker"], metadata["cik"]) == (ticker, COMPANIES[ticker])


def test_command_rejects_unsupported_ticker(capsys):
    with pytest.raises(SystemExit):
        main(["AAPL", "TSLA"])
    assert "unsupported ticker: TSLA" in capsys.readouterr().err
