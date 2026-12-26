# FilingsIQ

AI-powered financial document intelligence: retrieve, analyze, compare and
explain public company filings with source-grounded answers.

**Status:** early development. The first module downloads the latest
10-K filings of Apple, Microsoft and NVIDIA from SEC EDGAR.

## Setup

Requires Python 3.12 or newer.

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env           # Windows: copy .env.example .env
```

Then put your own name and contact email in `.env`. The SEC asks automated
clients to identify themselves this way. `.env` is ignored by Git.

## Usage

```bash
python -m filingsiq.sec.download              # all three companies
python -m filingsiq.sec.download MSFT NVDA    # only these
```

This writes two files to `data/raw/<ticker>/<accession number>/`: the filing's
primary HTML document, unmodified, and `metadata.json` with its dates, source
URL and SHA-256 hash.

## Tests

```bash
pytest            # unit tests, no network
pytest -m live    # downloads the real filings, needs SEC_USER_AGENT
```

## Design decisions

- **Rate limit:** the SEC allows [10 requests per second][access]. The client
  spaces requests to 5 per second, and retries count toward that.
- **Retries:** timeouts, connection errors, 429 and 5xx responses are tried up
  to 4 times with exponential backoff, honoring `Retry-After` up to 60 seconds.
  Other errors, such as 403 and 404, fail immediately.
- **Amendments:** 10-K/A filings are excluded, because they often contain only
  part of the report.

## Known limitations

- Only AAPL, MSFT and NVDA are supported. Fiscal years end in different months,
  so the latest 10-Ks do not cover the same period. Compare `period_end` first.
- `period_start` in `metadata.json` is `null`: the SEC submissions feed gives
  only the period end. It will be read from XBRL data in a later milestone.
- Only the feed's recent filings are searched, not its older archive files.
- The rate limit applies per client instance, not across processes.

[access]: https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data
