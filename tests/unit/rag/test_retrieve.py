"""Rank fusion, query building and the fake embedder."""

from __future__ import annotations

from uuid import UUID

import pytest

from app.rag.embeddings import UNRELATED, FakeEmbedder, tokenize
from app.rag.retrieve import (
    and_tsquery,
    content_tokens,
    or_tsquery,
    reciprocal_rank_fusion,
    vector_literal,
)

A, B, C, D = (UUID(int=value) for value in (1, 2, 3, 4))


def test_fusion_adds_the_votes_of_every_list() -> None:
    scores = reciprocal_rank_fusion([A, B, C], [B, A, D], k=60)

    # A and B are both ranked first and second: same total. Single-list items score less.
    assert scores[A] == pytest.approx(scores[B])
    assert scores[B] > scores[C]
    assert scores[C] == scores[D] == 1 / 63


def test_fusion_treats_a_single_list_as_its_ranking() -> None:
    scores = reciprocal_rank_fusion([C, A])
    assert list(sorted(scores, key=scores.get, reverse=True)) == [C, A]


def test_content_tokens_drop_stopwords_and_short_words() -> None:
    assert content_tokens("В течение какого срока можно вернуть товар?") == [
        "течение",
        "срока",
        "вернуть",
        "товар",
    ]
    assert content_tokens("и а бы") == []


def test_a_preposition_is_not_evidence_of_what_is_asked() -> None:
    """ "За" kept the question about bonuses from matching as a whole: no section has that
    preposition, and so the search fell back to any word — to every section about orders."""
    assert content_tokens("Когда начисляются бонусы за заказ?") == [
        "начисляются",
        "бонусы",
        "заказ",
    ]


def test_lexical_query_builders() -> None:
    word = "plainto_tsquery('russian', :t{0}) || plainto_tsquery('simple', :t{0})"
    expression, params = and_tsquery(["срок", "возврат"])
    # Each word in brackets: read from left to right, `a || b && c` asks for `c` alone.
    assert expression == f"({word.format(0)}) && ({word.format(1)})"
    assert params == {"t0": "срок", "t1": "возврат"}

    expression, params = or_tsquery(["срок", "возврат"])
    assert expression == f"({word.format(0)}) || ({word.format(1)})"
    assert params == {"t0": "срок", "t1": "возврат"}


def test_vector_literal_is_postgres_syntax() -> None:
    assert vector_literal([0.5, -1.0, 0.123456789]) == "[0.5000000,-1.0000000,0.1234568]"


def test_fake_embedder_is_deterministic_and_prefers_shared_words() -> None:
    embedder = FakeEmbedder()
    first = embedder.vector("срок возврата товара")
    same = embedder.vector("срок возврата товара")
    related = embedder.vector("в течение какого срока можно вернуть товар")
    unrelated = embedder.vector("рецепт борща")

    def cosine(left: list[float], right: list[float]) -> float:
        return sum(x * y for x, y in zip(left, right, strict=True))

    assert first == same
    assert cosine(first, related) > cosine(first, unrelated)
    assert tokenize("Возврата ТОВАРОМ") == ["возвр", "товар"]


def test_question_words_are_not_evidence_that_the_base_answers() -> None:
    # "Сколько", "когда" and "где" ask; they do not say what is asked about.
    assert content_tokens("Сколько будет два плюс два?") == ["два", "плюс", "два"]
    assert content_tokens("Когда вернутся деньги?") == ["вернутся", "деньги"]
    assert content_tokens("В каком году основан город?") == ["году", "основан", "город"]


def test_the_fake_embedder_puts_unrelated_texts_where_a_model_puts_them() -> None:
    """Not at zero: a real model keeps 0.25–0.40 between texts that have nothing in common."""
    embedder = FakeEmbedder()

    def cosine(left: str, right: str) -> float:
        pairs = zip(embedder.vector(left), embedder.vector(right), strict=True)
        return sum(x * y for x, y in pairs)

    assert cosine("рецепт борща", "прогноз погоды") == pytest.approx(UNRELATED)
    assert cosine("срок возврата товара", "срок возврата товара") == pytest.approx(1.0)
    # A question against the text that answers it: well above two texts with nothing in common.
    shared = cosine("срок возврата товара", "в течение какого срока можно вернуть товар")
    assert UNRELATED + 0.1 < shared < 1.0
