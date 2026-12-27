"""Check written answers: python -m filingsiq.rag.evaluate_answers

This calls the Claude API once per question, which costs money.
"""

import json
from pathlib import Path

import anthropic

from filingsiq.config import ConfigError, get_llm_model, load_env_file
from filingsiq.rag.answer import (
    TOP_K,
    Answer,
    AnswerError,
    answer_question,
    create_client,
)
from filingsiq.rag.embeddings import Embedder
from filingsiq.rag.evaluate import DATASET, has_evidence
from filingsiq.rag.index import INDEX_DIR, FilingIndex, FilingIndexError

UNANSWERABLE = Path("evals/unanswerable.json")


def cites_evidence(answer: Answer, evidence: list[dict]) -> bool:
    return any(
        has_evidence(source.paragraph, evidence)
        for statement in answer.statements
        for source in statement.sources
    )


def main() -> None:
    load_env_file()
    answerable = json.loads(DATASET.read_text(encoding="utf-8"))
    unanswerable = json.loads(UNANSWERABLE.read_text(encoding="utf-8"))
    if answerable["filings"] != unanswerable["filings"]:
        raise SystemExit(f"{DATASET} and {UNANSWERABLE} are for different filings")
    model = get_llm_model()
    found = cited = refused = statements = no_source = bad_numbers = tokens_in = 0
    tokens_out = 0
    try:
        client = create_client()
        index = FilingIndex(INDEX_DIR, Embedder())
        for item in answerable["questions"] + unanswerable["questions"]:
            ticker, question = item["ticker"], item["question"]
            hits = index.search(question, top_k=TOP_K, ticker=ticker)
            if any(h.accession_number != answerable["filings"][ticker] for h in hits):
                raise SystemExit(
                    f"{DATASET} was not written for the indexed {ticker} 10-K"
                )
            answer = answer_question(client, model, question, hits)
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
            print(f"{result:<18}  {ticker}  {question}")
    except (ConfigError, FilingIndexError, AnswerError) as exc:
        raise SystemExit(str(exc)) from exc
    except anthropic.APIError as exc:
        raise SystemExit(f"Claude API error: {exc.message}") from exc

    total = len(answerable["questions"])
    print(f"\n{model}, {TOP_K} chunks per question")
    print(f"answered                      {found}/{total}")
    print(f"cites the listed evidence     {cited}/{total}")
    print(f"unanswerable, and not found   {refused}/{len(unanswerable['questions'])}")
    print(f"statements without a source   {no_source}/{statements}")
    print(f"statements with other numbers {bad_numbers}/{statements}")
    print(f"tokens                        {tokens_in:,} input, {tokens_out:,} output")


if __name__ == "__main__":
    main()
