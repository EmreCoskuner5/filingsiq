"""Turn text into vectors, so that texts with similar meaning are close together."""

import torch
from transformers import AutoModel, AutoTokenizer
from transformers.utils import logging as transformers_logging

MODEL = "BAAI/bge-small-en-v1.5"
# Pinned: vectors from different model versions must never be compared.
REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
MAX_MODEL_TOKENS = 512
BATCH_SIZE = 32
# The model was trained with this prefix on questions, and none on passages.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder:
    """Runs the model on the CPU. The first use downloads it from Hugging Face."""

    def __init__(self) -> None:
        transformers_logging.disable_progress_bar()
        self._tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
        self._model = AutoModel.from_pretrained(MODEL, revision=REVISION)
        self._model.eval()  # turns off dropout, so that results are repeatable

    def count_tokens(self, text: str) -> int:
        # verbose=False: a long paragraph is expected here, and split afterwards.
        encoded = self._tokenizer(text, add_special_tokens=False, verbose=False)
        return len(encoded["input_ids"])

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), BATCH_SIZE):
            vectors.extend(self._embed(texts[start : start + BATCH_SIZE]))
        return vectors

    def embed_query(self, question: str) -> list[float]:
        return self._embed([QUERY_PREFIX + question])[0]

    def _embed(self, texts: list[str]) -> list[list[float]]:
        # Padding makes the texts of a batch equally long; the attention mask that
        # comes with it tells the model to ignore the padding.
        batch = self._tokenizer(texts, padding=True, return_tensors="pt")
        if batch["input_ids"].shape[1] > MAX_MODEL_TOKENS:
            raise ValueError(f"a text is longer than {MAX_MODEL_TOKENS} tokens")
        with torch.inference_mode():  # no training, so no gradients
            hidden = self._model(**batch).last_hidden_state
        # This model puts the meaning of the whole text in its first token, [CLS].
        # At length 1, the cosine similarity of two vectors is their dot product.
        return torch.nn.functional.normalize(hidden[:, 0], dim=1).tolist()
