"""Rank fusion, query building and the fake embedder."""

from __future__ import annotations

from uuid import UUID

import pytest

from app.rag.embeddings import FakeEmbedder, tokenize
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


def test_lexical_query_builders() -> None:
    expression, params = and_tsquery(["срок", "возврат"])
    assert expression.count("plainto_tsquery") == 4
    assert params == {"t0": "срок", "t1": "возврат"}

    expression, params = or_tsquery(["срок", "возврат"])
    assert expression.count("plainto_tsquery") == 4
    assert params == {"t0": "срок", "t1": "возврат"}
    assert " || " in expression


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
