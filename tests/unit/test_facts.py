import json
from datetime import date

import httpx
import pytest

from filingsiq.sec import facts
from filingsiq.sec.client import SecClient
from filingsiq.sec.facts import FactsError, main, select_annual_facts
from filingsiq.sec.filings import Filing

# All companies, dates and figures here are invented.
ACCESSION = "0000000001-03-000002"
FILING = Filing(
    cik="0000320193",
    company_name="Test Corp",
    form="10-K",
    accession_number=ACCESSION,
    filing_date=date(2003, 2, 1),
    period_end=date(2002, 12, 31),
    primary_document="test.htm",
)
YEARS = [(f"{year}-01-01", f"{year}-12-31") for year in (2000, 2001, 2002)]
CONTRACT_REVENUE = "RevenueFromContractWithCustomerExcludingAssessedTax"


def row(start, end, value, accession=ACCESSION):
    # Every row has the filing's fiscal year in `fy`, as in the SEC's data.
    return {"start": start, "end": end, "val": value, "accn": accession, "fy": 2002}


def three_years(*values):
    return [row(*period, value) for period, value in zip(YEARS, values, strict=True)]


def company_facts(**concepts):
    """Company Facts with valid defaults. Pass None to leave a concept out."""
    concepts = {
        "Revenues": three_years(1000, 1100, 1200),
        "OperatingIncomeLoss": three_years(100, -110, 120),
        "NetIncomeLoss": three_years(10, 11, 12),
    } | concepts
    return {
        "facts": {
            "us-gaap": {
                name: {"units": {"USD": rows}}
                for name, rows in concepts.items()
                if rows is not None
            }
        }
    }


def values(selected, metric):
    return [fact.value for fact in selected if fact.metric == metric]


def test_selects_three_years_with_dates_and_source():
    selected = select_annual_facts(company_facts(), FILING)
    assert values(selected, "revenue") == [1000, 1100, 1200]
    assert values(selected, "operating_income") == [100, -110, 120]
    assert values(selected, "net_income") == [10, 11, 12]
    latest = selected[2]
    assert (latest.period_start, latest.period_end) == (date(2002, 1, 1), date(2002, 12, 31))
    assert (latest.concept, latest.unit) == ("Revenues", "USD")
    assert latest.accession_number == ACCESSION


@pytest.mark.parametrize("concept", ["Revenues", CONTRACT_REVENUE])
def test_finds_revenue_under_either_concept(concept):
    data = company_facts(**({"Revenues": None} | {concept: three_years(7, 8, 9)}))
    selected = select_annual_facts(data, FILING)
    assert values(selected, "revenue") == [7, 8, 9]
    assert selected[0].concept == concept


def test_ignores_other_filings_and_quarters():
    noise = [
        row(*YEARS[1], 999, accession="0000000001-02-000001"),  # before a restatement
        row("2002-10-01", "2002-12-31", 300),
    ]
    data = company_facts(Revenues=noise + three_years(1000, 1100, 1200))
    assert values(select_annual_facts(data, FILING), "revenue") == [1000, 1100, 1200]


def test_accepts_53_week_year():
    # 52, 52 and 53 weeks: 364, 364 and 371 days.
    periods = [
        ("1999-12-27", "2000-12-24"),
        ("2000-12-25", "2001-12-23"),
        ("2001-12-24", "2002-12-29"),
    ]
    rows = [row(*period, 5) for period in periods]
    data = company_facts(Revenues=rows, OperatingIncomeLoss=rows, NetIncomeLoss=rows)
    filing = Filing(**(vars(FILING) | {"period_end": date(2002, 12, 29)}))
    assert len(select_annual_facts(data, filing)) == 9


def test_same_value_under_both_concepts_is_not_a_conflict():
    data = company_facts(**{CONTRACT_REVENUE: three_years(1000, 1100, 1200)})
    assert values(select_annual_facts(data, FILING), "revenue") == [1000, 1100, 1200]


SHIFTED = [
    row("1999-12-31", "2000-12-31", 10),
    row(*YEARS[1], 11),
    row(*YEARS[2], 12),
]


@pytest.mark.parametrize(
    ("concepts", "message"),
    [
        ({"NetIncomeLoss": None}, "net_income .* found none"),
        ({"NetIncomeLoss": three_years(10, 11, 12)[:2]}, "net_income .* expected 3"),
        ({CONTRACT_REVENUE: three_years(1000, 1100, 1250)}, "two values: 1250 .* 1200"),
        ({"NetIncomeLoss": SHIFTED}, "net_income .* other metrics cover"),
    ],
    ids=["missing-metric", "missing-year", "conflicting-values", "different-periods"],
)
def test_bad_data_raises(concepts, message):
    with pytest.raises(FactsError, match=message):
        select_annual_facts(company_facts(**concepts), FILING)


def test_figures_must_reach_the_filing_period_end():
    filing = Filing(**(vars(FILING) | {"period_end": date(2003, 12, 31)}))
    with pytest.raises(FactsError, match="up to 2003-12-31"):
        select_annual_facts(company_facts(), filing)


def test_command_saves_json_and_prints_table(monkeypatch, tmp_path, capsys):
    submissions = {
        "name": "Test Corp",
        "filings": {
            "recent": {
                "form": ["10-K"],
                "accessionNumber": [ACCESSION],
                "filingDate": ["2003-02-01"],
                "reportDate": ["2002-12-31"],
                "primaryDocument": ["test.htm"],
            }
        },
    }
    in_millions = [row(*period, 1_234_000_000) for period in YEARS]
    responses = {
        "https://data.sec.gov/submissions/CIK0000789019.json": submissions,
        "https://data.sec.gov/api/xbrl/companyfacts/CIK0000789019.json": company_facts(
            Revenues=in_millions
        ),
    }
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json=responses[str(request.url)])
    )
    monkeypatch.setenv("SEC_USER_AGENT", "Test test@test.invalid")
    monkeypatch.setattr(
        facts,
        "SecClient",
        lambda user_agent: SecClient(
            user_agent, transport=transport, sleep=lambda seconds: None
        ),
    )
    main(["msft", "--output-dir", str(tmp_path)])

    path = tmp_path / "MSFT" / ACCESSION / "financials.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["filing_date"] == "2003-02-01"
    assert saved["source_url"].endswith("/789019/000000000103000002/test.htm")
    assert len(saved["facts"]) == 9
    assert saved["facts"][2] == {
        "metric": "revenue",
        "concept": "Revenues",
        "value": 1_234_000_000,
        "unit": "USD",
        "period_start": "2002-01-01",
        "period_end": "2002-12-31",
        "accession_number": ACCESSION,
    }
    last_line = capsys.readouterr().out.splitlines()[-1]
    assert last_line.split()[:4] == ["MSFT", "2002-01-01", "2002-12-31", "1,234"]
