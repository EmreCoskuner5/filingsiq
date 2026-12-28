"""Check written answers: python -m filingsiq.rag.evaluate_answers [--top-k 20]

This runs the local model once per question, so it can take several minutes.
"""

import argparse
import json
from pathlib import Path

from filingsiq.config import ConfigError, get_llm_model, get_ollama_url, load_env_file
from filingsiq.rag.answer import TOP_K
from filingsiq.rag.embeddings import Embedder
from filingsiq.rag.evaluate import DATASET, has_evidence
from filingsiq.rag.index import INDEX_DIR, FilingIndex, FilingIndexError
from filingsiq.rag.ollama import OllamaWriter
from filingsiq.rag.statements import Answer, AnswerError, LLMError

UNANSWERABLE = Path("evals/unanswerable.json")


def cites_evidence(answer: Answer, evidence: list[dict]) -> bool:
    return any(
        has_evidence(source.paragraph, evidence)
        for statement in answer.statements
        for source in statement.sources
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Check the local model's answers.")
    parser.add_argument("--top-k", type=int, default=TOP_K, help="chunks to read")
    top_k = parser.parse_args(argv).top_k
    if top_k < 1:
        parser.error("--top-k must be at least 1")
    load_env_file()
    answerable = json.loads(DATASET.read_text(encoding="utf-8"))
    unanswerable = json.loads(UNANSWERABLE.read_text(encoding="utf-8"))
    if answerable["filings"] != unanswerable["filings"]:
        raise SystemExit(f"{DATASET} and {UNANSWERABLE} are for different filings")
    model = get_llm_model()
    found = cited = refused = statements = no_source = bad_numbers = 0
    tokens_in = tokens_out = failed = 0
    try:
        writer = OllamaWriter(model, get_ollama_url())
        index = FilingIndex(INDEX_DIR, Embedder())
        for item in answerable["questions"] + unanswerable["questions"]:
            ticker, question = item["ticker"], item["question"]
            hits = index.search(question, top_k=top_k, ticker=ticker)
            if any(h.accession_number != answerable["filings"][ticker] for h in hits):
                raise SystemExit(
                    f"{DATASET} was not written for the indexed {ticker} 10-K"
                )
            try:
                answer = writer.answer(question, hits)
            except AnswerError as exc:  # counts as wrong, and the others still run
                failed += 1
                print(f"{'FAILED':<18}  {ticker}  {question} ({exc})")
                continue
            tokens_in += answer.input_tokens
            tokens_out += answer.output_tokens
            statements += len(answer.statements)
            no_source += sum(not s.sources for s in answer.statements)
            bad_numbers += sum(
                bool(s.sources and s.unsupported_numbers) for s in answer.statements
            )
            if evidence := item.get("evidence"):
                found += answer.found
                cited += cites_evidence(answer, evidence)
                result = (
                    "not found" if not answer.found
                    else "evidence cited" if cites_evidence(answer, evidence)
                    else "other sources"
                )
            else:
                refused += not answer.found
                result = "WRONGLY ANSWERED" if answer.found else "not found, correct"
            print(f"{result:<18}  {ticker}  {question}", flush=True)
    except (ConfigError, FilingIndexError, LLMError) as exc:
        raise SystemExit(str(exc)) from exc

    total = len(answerable["questions"])
    print(f"\n{model}, {top_k} chunks per question")
    print(f"answered                      {found}/{total}")
    print(f"cites the listed evidence     {cited}/{total}")
    print(f"unanswerable, and not found   {refused}/{len(unanswerable['questions'])}")
    print(f"failed, no usable answer      {failed}")
    print(f"statements without a source   {no_source}/{statements}")
    print(f"statements with other numbers {bad_numbers}/{statements}")
    print(f"tokens                        {tokens_in:,} input, {tokens_out:,} output")


if __name__ == "__main__":
    main()
