from filingsiq.rag.ranking import bm25_ranking, fuse, keywords


def test_keywords_drop_question_words_and_keep_numbers():
    assert keywords("Why did NVIDIA’s H20 cost $4.5 billion?") == [
        "nvidia", "h20", "cost", "4.5", "billion",
    ]


def test_bm25_prefers_the_rare_word():
    texts = {"a": "revenue revenue", "b": "groq", "c": "revenue", "d": "revenue"}
    assert bm25_ranking("Groq revenue", texts)[0] == "b"


def test_bm25_prefers_the_shorter_of_two_texts_with_the_word():
    texts = {"long": "tax " + "other " * 50, "short": "tax rate"}
    assert bm25_ranking("tax", texts) == ["short", "long"]


def test_bm25_leaves_out_texts_without_a_shared_word():
    assert bm25_ranking("What about the tax?", {"a": "tax", "b": "what the"}) == ["a"]
    assert bm25_ranking("tax", {}) == []


def test_fuse_rewards_ids_that_both_rankings_like():
    assert fuse([["a", "b", "c"], ["d", "b", "e"]])[0] == "b"


def test_fuse_of_one_ranking_keeps_its_order():
    assert fuse([["c", "a", "b"]]) == ["c", "a", "b"]
