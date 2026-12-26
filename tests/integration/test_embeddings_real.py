"""Runs the real embedding model, only with: pytest -m model"""

import pytest

from filingsiq.rag.embeddings import Embedder

pytestmark = pytest.mark.model


@pytest.fixture(scope="module")
def embedder():
    return Embedder()


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def test_meaning_counts_more_than_shared_words(embedder):
    query = embedder.embed_query("Which suppliers does the company rely on?")
    related, unrelated = embedder.embed_passages(
        [
            "Components are purchased from a small number of vendors.",
            "The company does not rely on a single tax jurisdiction.",
        ]
    )
    assert len(query) == 384
    assert dot(query, query) == pytest.approx(1, abs=1e-5)
    assert dot(query, related) > dot(query, unrelated)


def test_padding_does_not_change_a_vector(embedder):
    text = "Short text."
    [alone] = embedder.embed_passages([text])
    batched = embedder.embed_passages([text, "A much longer text. " * 20])[0]
    assert dot(alone, batched) == pytest.approx(1, abs=1e-4)


def test_too_long_text_is_an_error_not_a_silent_cut(embedder):
    with pytest.raises(ValueError, match="longer than 512"):
        embedder.embed_passages(["word " * 600])
