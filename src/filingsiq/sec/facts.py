"""Extract annual financials from XBRL: python -m filingsiq.sec.facts [TICKER ...]"""

import json
import logging
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any

from filingsiq.config import get_sec_user_agent, load_env_file
from filingsiq.sec.cli import parse_args
from filingsiq.sec.client import SecClient
from filingsiq.sec.filings import COMPANIES, Filing, fetch_latest_10k

# Metric -> the US GAAP concepts that companies report it under.
CONCEPTS = {
    "revenue": ("RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues"),
    "operating_income": ("OperatingIncomeLoss",),
    "net_income": ("NetIncomeLoss",),
}
UNIT = "USD"
# Fiscal years last 52 or 53 weeks, or a calendar year: 364 to 371 days.
MIN_YEAR_DAYS, MAX_YEAR_DAYS = 350, 380
YEARS_IN_10K = 3  # a 10-K income statement covers three fiscal years


class FactsError(ValueError):
    """The XBRL data is missing or contradicts itself. We never guess a figure."""


@dataclass(frozen=True)
class FinancialFact:
    metric: str
    concept: str
    value: int
    unit: str
    period_start: date
    period_end: date
    accession_number: str  # the filing that reported this value


def fetch_annual_facts(client: SecClient, filing: Filing) -> list[FinancialFact]:
    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{filing.cik}.json"
    return select_annual_facts(client.get(url).json(), filing)


def select_annual_facts(
    company_facts: dict[str, Any], filing: Filing
) -> list[FinancialFact]:
    """Return each metric's three fiscal years as reported in `filing`, oldest first.

    Older filings are ignored, because their figures may have been restated since.
    The `fy` field is ignored too: it is the filing's fiscal year, not the figure's.
    """
    us_gaap = company_facts["facts"]["us-gaap"]
    facts = []
    expected_periods = None
    for metric in CONCEPTS:
        by_period = _select_metric(us_gaap, metric, filing)
        periods = sorted(by_period)
        if len(periods) != YEARS_IN_10K or periods[-1][1] != filing.period_end:
            raise FactsError(
                f"{metric} in {filing.accession_number}: expected {YEARS_IN_10K} "
                f"fiscal years up to {filing.period_end}, found {_describe(periods)}"
            )
        expected_periods = expected_periods or periods
        if periods != expected_periods:
            raise FactsError(
                f"{metric} in {filing.accession_number} covers {_describe(periods)}, "
                f"other metrics cover {_describe(expected_periods)}"
            )
        facts += [by_period[period] for period in periods]
    return facts


def _select_metric(
    us_gaap: dict[str, Any], metric: str, filing: Filing
) -> dict[tuple[date, date], FinancialFact]:
    """Map each fiscal year's (start, end) to the metric's value in `filing`."""
    by_period: dict[tuple[date, date], FinancialFact] = {}
    for concept in CONCEPTS[metric]:
        for row in us_gaap.get(concept, {}).get("units", {}).get(UNIT, []):
            if row["accn"] != filing.accession_number:
                continue
            start, end = date.fromisoformat(row["start"]), date.fromisoformat(row["end"])
            # Both the first and the last day belong to the period.
            if not MIN_YEAR_DAYS <= (end - start).days + 1 <= MAX_YEAR_DAYS:
                continue
            fact = FinancialFact(
                metric, concept, row["val"], UNIT, start, end, row["accn"]
            )
            known = by_period.setdefault((start, end), fact)
            if known.value != fact.value:
                raise FactsError(
                    f"{metric} for {start} to {end} in {filing.accession_number} has "
                    f"two values: {known.value} ({known.concept}) and "
                    f"{fact.value} ({fact.concept})"
                )
    return by_period


def _describe(periods: list[tuple[date, date]]) -> str:
    return ", ".join(f"{start} to {end}" for start, end in periods) or "none"


def save_facts(
    facts: list[FinancialFact], filing: Filing, ticker: str, output_dir: Path
) -> Path:
    """Write the figures and their source filing to financials.json."""
    path = output_dir / ticker / filing.accession_number / "financials.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    document = {
        "ticker": ticker,
        "cik": filing.cik,
        "company_name": filing.company_name,
        "form": filing.form,
        "filing_date": filing.filing_date,
        "source_url": filing.document_url,
        "facts": [asdict(fact) for fact in facts],
    }
    # default=str writes dates in ISO format.
    path.write_text(
        json.dumps(document, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    return path


def format_table(facts_by_ticker: dict[str, list[FinancialFact]]) -> str:
    """One row per company and fiscal year, in millions of USD."""
    header = f"{'':6}{'period start':14}{'period end':12}"
    lines = [header + "".join(f"{metric:>18}" for metric in CONCEPTS)]
    for ticker, facts in facts_by_ticker.items():
        values = {(fact.period_end, fact.metric): fact.value for fact in facts}
        for start, end in sorted({(f.period_start, f.period_end) for f in facts}):
            row = f"{ticker:6}{start!s:14}{end!s:12}"
            lines.append(
                row + "".join(f"{values[end, m] / 1e6:>18,.0f}" for m in CONCEPTS)
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(
        "Extract revenue, operating income and net income from the latest 10-K filings.",
        Path("data/facts"),
        argv,
    )
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    load_env_file()
    facts_by_ticker = {}
    with SecClient(get_sec_user_agent()) as client:
        for ticker in args.tickers:
            filing = fetch_latest_10k(client, COMPANIES[ticker])
            facts_by_ticker[ticker] = fetch_annual_facts(client, filing)
            path = save_facts(facts_by_ticker[ticker], filing, ticker, args.output_dir)
            print(f"{ticker}: saved {path}")
    print("\nIn millions of USD. Fiscal years differ, so compare the dates first.\n")
    print(format_table(facts_by_ticker))


if __name__ == "__main__":
    main()
