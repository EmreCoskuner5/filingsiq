# FilingsIQ

AI-powered financial document intelligence: retrieve, analyze, compare and
explain public company filings with source-grounded answers.

**Status:** early development. Three commands work so far, for Apple, Microsoft
and NVIDIA. They download the latest 10-K filings from SEC EDGAR, extract
revenue, operating income and net income from the SEC's XBRL data, and extract
the text of Risk Factors and Management's Discussion and Analysis (MD&A).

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

```bash
python -m filingsiq.sec.facts                 # all three companies
```

This prints three fiscal years of revenue, operating income and net income, and
writes them to `data/facts/<ticker>/<accession number>/financials.json`. Every
figure keeps its XBRL concept, unit, period start and end, and source filing.

```bash
python -m filingsiq.sec.sections              # all three companies
```

This reads the downloaded filings, without a network connection, and writes
Risk Factors and MD&A to `data/sections/<ticker>/<accession number>/sections.json`.
Each section is a list of paragraphs and tables in reading order, each with the
page number printed in the filing, so that an answer can cite its source.

## Tests

```bash
pytest            # no network; also checks the filings in data/raw, if any
pytest -m live    # calls the real SEC servers, needs SEC_USER_AGENT
```

## Design decisions

- **Rate limit:** the SEC allows [10 requests per second][access]. The client
  spaces requests to 5 per second, and retries count toward that.
- **Retries:** timeouts, connection errors, 429 and 5xx responses are tried up
  to 4 times with exponential backoff, honoring `Retry-After` up to 60 seconds.
  Other errors, such as 403 and 404, fail immediately.
- **Amendments:** 10-K/A filings are excluded, because they often contain only
  part of the report.
- **One source per company:** financial figures come only from the latest 10-K,
  which reports three fiscal years. Older filings can disagree with it: Microsoft
  first reported fiscal 2017 revenue as $89.95 billion, then restated it to
  $96.57 billion a year later.
- **Fiscal years come from dates:** in Company Facts, `fy` is the year of the
  filing, not of the figure, so all three years in one 10-K share the same `fy`.
  Annual figures are the ones that span 350 to 380 days, which covers 52-week
  and 53-week years.
- **Revenue has two concepts:** NVIDIA's latest 10-K uses `Revenues`, Apple's and
  Microsoft's use `RevenueFromContractWithCustomerExcludingAssessedTax`.
- **No guessing:** missing or conflicting figures raise an error. So does a
  section whose heading is not found exactly once.
- **Sections are found by their full heading:** "Item 1A" alone also appears in
  the table of contents and at the top of every Microsoft page. A section ends at
  the heading of the next Item.
- **Text is kept as filed:** only whitespace, page headers and page footers
  change. A paragraph cut by a page break is rejoined if its first part does not
  end with punctuation, and it keeps the page number where it starts.
- **Tables stay separate from paragraphs:** they give context, and Microsoft also
  defines its metrics in them. Financial figures still come from XBRL.

## Known limitations

- Only AAPL, MSFT and NVDA are supported. Fiscal years end in different months,
  so the latest 10-Ks do not cover the same period. Compare `period_end` first.
- `period_start` in `metadata.json` is `null`: the SEC submissions feed gives
  only the period end. The XBRL figures in `financials.json` have both dates.
- Annual figures are shown with their own dates, not converted to a common
  period. The latest fiscal years of NVIDIA (ending 2026-01-25) and Apple (ending
  2026-09-26) share only 120 days. Aligning them needs quarterly data.
- Company Facts holds company-wide totals only, not segment or product figures.
- The section headings and page layouts are those of the three companies' latest
  10-Ks. A filing with another layout raises an error.
- Table rows drop their empty cells, so a value can lose its column if a row has a
  gap. Do not read figures from them.
- A section contains everything up to the next Item. Microsoft's MD&A therefore
  ends with its statement of management's responsibility.
- Only the feed's recent filings are searched, not its older archive files.
- The rate limit applies per client instance, not across processes.

[access]: https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data
