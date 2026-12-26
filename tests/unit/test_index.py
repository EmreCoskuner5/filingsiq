import pytest

from filingsiq.rag import index as index_module
from filingsiq.rag.chunks import Paragraph
from filingsiq.rag.index import FilingIndex, FilingIndexError
from filingsiq.rag.search import format_hit

TOPICS = ("supply", "currency", "tax")


class FakeEmbedder:
    """One dimension per topic word, so that the closest text is predictable."""

    def count_tokens(self, text):
        return 200  # every paragraph becomes its own chunk

    def embed_passages(self, texts):
        return [[text.lower().count(t) + 0.01 for t in TOPICS] for text in texts]

    def embed_query(self, question):
        return self.embed_passages([question])[0]


def document(ticker, accession_number="1", **sections):
    return {
        "ticker": ticker,
        "accession_number": accession_number,
        "period_end": "2026-09-26",
        "source_url": f"https://www.sec.gov/{ticker}.htm",
        "sections": {
            name: [
                {"kind": "paragraph", "text": text, "page": page}
                for page, text in blocks
            ]
            for name, blocks in sections.items()
        },
    }


@pytest.fixture
def index(tmp_path):
    index = FilingIndex(tmp_path, FakeEmbedder())
    aapl = document(
        "AAPL",
        risk_factors=[(8, "Supply shortages."), (18, "Currency changes.")],
        mda=[(28, "Tax and supply.")],
    )
    index.replace_ticker("AAPL", [aapl])
    msft = document("MSFT", "9", risk_factors=[(22, "Supply.")])
    index.replace_ticker("MSFT", [msft])
    return index


def test_the_closest_chunk_comes_first_with_its_source(index):
    hit = index.search("currency", ticker="AAPL")[0]
    assert hit.paragraphs == (Paragraph("Currency changes.", 18),)
    assert (hit.ticker, hit.section, hit.accession_number, hit.period_end) == (
        "AAPL", "risk_factors", "1", "2026-09-26",
    )
    assert hit.source_url == "https://www.sec.gov/AAPL.htm"


def test_filters_by_company_and_section(index):
    assert {h.ticker for h in index.search("supply")} == {"AAPL", "MSFT"}
    assert {h.ticker for h in index.search("supply", ticker="MSFT")} == {"MSFT"}
    [hit] = index.search("supply", ticker="AAPL", section="mda")
    assert hit.text == "Tax and supply."


def test_top_k_limits_the_results(index):
    assert len(index.search("supply", top_k=2)) == 2


def test_modes_use_meaning_words_or_both(tmp_path):
    index = FilingIndex(tmp_path, FakeEmbedder())
    texts = ["Supply supply.", "Groq license.", "Supply from Groq."]
    blocks = [(page, text) for page, text in enumerate(texts, start=1)]
    index.replace_ticker("NVDA", [document("NVDA", mda=blocks)])

    def search(mode):
        return [h.text for h in index.search("Groq supply", mode=mode)]

    # The fake embedder knows "supply" but not "Groq", like a rare name.
    assert search("semantic")[-1] == "Groq license."
    assert search("keyword")[0] == search("hybrid")[0] == "Supply from Groq."
    assert index.search("unknown words", mode="keyword") == []


def test_reindexing_replaces_only_that_company(index):
    index.replace_ticker("AAPL", [document("AAPL", "2", mda=[(5, "New tax.")])])
    assert [h.accession_number for h in index.search("tax", ticker="AAPL")] == ["2"]
    assert len(index.search("supply", ticker="MSFT")) == 1


def test_the_index_is_stored_on_disk(index, tmp_path):
    reopened = FilingIndex(tmp_path, FakeEmbedder())
    assert reopened.search("tax", ticker="AAPL")[0].text == "Tax and supply."


def test_an_empty_index_says_what_to_run(tmp_path):
    with pytest.raises(FilingIndexError, match="filingsiq.rag.index"):
        FilingIndex(tmp_path, FakeEmbedder()).search("tax")


def test_an_index_from_another_model_is_refused(index, tmp_path, monkeypatch):
    monkeypatch.setattr(index_module, "MODEL_ID", "other-model@1")
    with pytest.raises(FilingIndexError, match="Delete it and rebuild"):
        FilingIndex(tmp_path, FakeEmbedder())


def test_output_shows_the_page_of_every_paragraph(index):
    text = format_hit(1, index.search("currency", ticker="AAPL")[0])
    assert "AAPL 10-K for period ending 2026-09-26, risk_factors" in text
    assert "p. 18: Currency changes." in text
