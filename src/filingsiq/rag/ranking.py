"""Rank texts by keywords (BM25), and combine rankings into one."""

import math
import re
from collections import Counter

# Standard BM25 settings, not tuned on our small evaluation set.
K1 = 1.5  # how much repeating a word still helps
B = 0.75  # how strongly long texts are held back
RRF_K = 60  # from the paper that introduced reciprocal rank fusion

# "revenue", "h200", "85.8", and "ai's" as "ai" and "s".
WORD = re.compile(r"[a-z0-9]+(?:\.[0-9]+)*")
# Words that shape a question but not its topic. Filings rarely use some of them,
# such as "who", so BM25 would treat them as important.
STOP_WORDS = frozenset(
    "a an and are as at be by can could did do does for from had has have how if in "
    "is it its may might of on or s so that the their this to was were what when "
    "where which who whom whose why will with would".split()
)


def keywords(text: str) -> list[str]:
    return [w for w in WORD.findall(text.lower()) if w not in STOP_WORDS]


def bm25_ranking(question: str, texts: dict[str, str]) -> list[str]:
    """Ids of the texts that share a word with the question, best first.

    A shared word counts more if few texts contain it, and if it is a larger part
    of the text.
    """
    counts = {id_: Counter(keywords(text)) for id_, text in texts.items()}
    lengths = {id_: count.total() for id_, count in counts.items()}
    average_length = sum(lengths.values()) / max(len(lengths), 1)
    scores: Counter[str] = Counter()
    for word in set(keywords(question)):
        containing = [id_ for id_, count in counts.items() if word in count]
        rarity = math.log(
            1 + (len(texts) - len(containing) + 0.5) / (len(containing) + 0.5)
        )
        for id_ in containing:
            frequency = counts[id_][word]
            length_factor = 1 - B + B * lengths[id_] / average_length
            scores[id_] += (
                rarity * frequency * (K1 + 1) / (frequency + K1 * length_factor)
            )
    return sorted(scores, key=lambda id_: (-scores[id_], id_))


def fuse(rankings: list[list[str]]) -> list[str]:
    """Reciprocal rank fusion: an id earns 1 / (60 + rank) from each ranking.

    Only ranks are used, because a cosine and a BM25 score have different scales.
    """
    scores: Counter[str] = Counter()
    for ranking in rankings:
        for rank, id_ in enumerate(ranking, start=1):
            scores[id_] += 1 / (RRF_K + rank)
    return sorted(scores, key=lambda id_: (-scores[id_], id_))
