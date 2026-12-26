"""Download Apple's latest 10-K: python -m filingsiq.sec.download"""

import argparse
import hashlib
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

from filingsiq.config import get_sec_user_agent, load_env_file
from filingsiq.sec.client import SecClient
from filingsiq.sec.filings import APPLE_CIK, APPLE_TICKER, Filing, fetch_latest_10k


def download_filing(
    client: SecClient, filing: Filing, ticker: str, output_dir: Path
) -> Path:
    """Save the filing's HTML and metadata.json, and return their directory."""
    content = client.get(filing.document_url).content

    target = output_dir / ticker / filing.accession_number
    target.mkdir(parents=True, exist_ok=True)
    document_path = target / Path(filing.primary_document).name
    document_path.write_bytes(content)  # raw bytes, so the hash matches the source

    metadata = {
        "ticker": ticker,
        "cik": filing.cik,
        "company_name": filing.company_name,
        "form": filing.form,
        "accession_number": filing.accession_number,
        "filing_date": filing.filing_date.isoformat(),
        # The submissions feed has no period start. It stays null, never guessed,
        # until it can be read from the filing's XBRL data.
        "period_start": None,
        "period_end": filing.period_end.isoformat(),
        "source_url": filing.document_url,
        "document_file": document_path.name,
        "sha256": hashlib.sha256(content).hexdigest(),
        "size_bytes": len(content),
        "downloaded_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    # Written last: if metadata.json exists, the document was saved completely.
    (target / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Apple's latest 10-K filing.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw"))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    load_env_file()
    with SecClient(get_sec_user_agent()) as client:
        filing = fetch_latest_10k(client, APPLE_CIK)
        target = download_filing(client, filing, APPLE_TICKER, args.output_dir)
    print(f"Saved {filing.form} for period ending {filing.period_end} to {target}")


if __name__ == "__main__":
    main()
