"""Гибридный поиск: pgvector плюс полнотекстовый поиск Postgres, слияние по взаимным рангам."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.rag.embeddings import Embedder

RetrievalMode = Literal["hybrid", "vector"]

RRF_K = 60
WORD = re.compile(r"[A-Za-zА-Яа-яЁё0-9]{2,}")
# Служебные и вопросительные слова: они никогда не
# считаются признаком того, что в базе знаний есть ответ.
STOPWORDS = frozenset(
    [
        "в",
        "во",
        "на",
        "к",
        "с",
        "у",
        "о",
        "от",
        "до",
        "об",
        "из",
        "по",
        "и",
        "а",
        "но",
        "или",
        "как",
        "что",
        "чем",
        "это",
        "этот",
        "эта",
        "эти",
        "тот",
        "те",
        "же",
        "ли",
        "бы",
        "не",
        "можно",
        "надо",
        "нужно",
        "мой",
        "моя",
        "моё",
        "ваш",
        "ваша",
        "ваше",
        "мне",
        "вам",
        "меня",
        "тебя",
        "вас",
        "его",
        "её",
        "их",
        "он",
        "она",
        "оно",
        "они",
        "при",
        "про",
        "для",
        "без",
        "под",
        "над",
        "за",
        "ко",
        "со",
        "изо",
        "обо",
        "ото",
        "мы",
        "вы",
        "я",
        "ты",
        "есть",
        "был",
        "была",
        "было",
        "были",
        "будет",
        "какой",
        "какая",
        "какое",
        "какие",
        "какого",
        "каком",
        "какую",
        "каким",
        "какими",
        "каковых",
        "который",
        "которая",
        "которое",
        "которые",
        "которого",
        "которой",
        "которых",
        "которую",
        "которым",
        "которыми",
        "сколько",
        "когда",
        "где",
        "куда",
        "кто",
        "почему",
        "откуда",
    ]
)

#: Насколько полное лексическое совпадение поднимает лучший результат векторного поиска. Оно
#: ручается за этот результат; само по себе это лишь общие слова — вопрос про арифметику и
#: раздел про доставку делят слово «два». Калибруется скриптом `scripts/calibrate_retrieval.py`.
LEXICAL_MATCH_BONUS = 0.10


@dataclass(frozen=True, slots=True)
class RetrievalConfig:
    mode: RetrievalMode = "hybrid"
    top_k: int = 6
    candidate_k: int = 20
    # Ниже этого уровня в базе знаний нет надёжного ответа, и бот эскалирует.
    min_relevance: float = 0.55


@dataclass(slots=True)
class ChunkRef:
    chunk_id: UUID
    doc_id: str
    version: str
    position: int
    heading_path: list[str]
    content: str
    cosine: float
    lexical_rank: int | None
    score: float

    @property
    def source(self) -> str:
        return f"{self.doc_id} v{self.version} · {' / '.join(self.heading_path)}"


@dataclass(slots=True)
class RetrievalResult:
    query: str
    mode: RetrievalMode
    chunks: list[ChunkRef]
    relevance: float
    min_relevance: float

    @property
    def below_threshold(self) -> bool:
        return self.relevance < self.min_relevance


_VECTOR_SQL = """
SELECT c.chunk_id, c.doc_id, c.version, c.position, c.heading_path, c.content,
       1 - (c.embedding <=> :query) AS cosine
FROM rag_chunks c
JOIN rag_index_versions v ON v.doc_id = c.doc_id AND v.version = c.version
WHERE v.is_active
ORDER BY c.embedding <=> :query
LIMIT :limit
"""

# `russian` приводит формы слов к основе, `simple` хранит точные токены вроде артикулов.
# Литерал весов содержит фигурные скобки, поэтому шаблон заполняется через replace, а не format.
_LEXICAL_SQL = """
WITH q AS (SELECT {tsq} AS tsq)
SELECT c.chunk_id, c.doc_id, c.version, c.position, c.heading_path, c.content,
       ts_rank_cd('{1,1,1,1}', c.tsv, q.tsq) AS rank
FROM q, rag_chunks c
JOIN rag_index_versions v ON v.doc_id = c.doc_id AND v.version = c.version
WHERE v.is_active AND c.tsv @@ q.tsq
ORDER BY rank DESC, c.doc_id, c.position
LIMIT :limit
"""


def content_tokens(query: str) -> list[str]:
    return [word.lower() for word in WORD.findall(query) if word.lower() not in STOPWORDS]


def and_tsquery(tokens: list[str]) -> tuple[str, dict[str, str]]:
    """Каждое содержательное слово запроса, каждое в обеих конфигурациях, все обязательны."""
    parts, params = [], {}
    for index, token in enumerate(tokens):
        # В скобках: `a || b && c` читается слева направо, у `||` и `&&` один
        # приоритет. Без скобок достаточно было бы одного последнего слова.
        parts.append(
            f"(plainto_tsquery('russian', :t{index}) || plainto_tsquery('simple', :t{index}))"
        )
        params[f"t{index}"] = token
    return " && ".join(parts), params


def or_tsquery(tokens: list[str]) -> tuple[str, dict[str, str]]:
    """Любое из содержательных слов: запасной вариант для вопросов, которые не совпадают целиком."""
    expression, params = and_tsquery(tokens)
    return expression.replace(" && ", " || "), params


def reciprocal_rank_fusion(*rankings: list[UUID], k: int = RRF_K) -> dict[UUID, float]:
    """Каждый список отдаёт своим элементам голос 1 / (k + rank);
    побеждают элементы, стоящие высоко в нескольких списках."""
    scores: dict[UUID, float] = {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, start=1):
            scores[chunk] = scores.get(chunk, 0.0) + 1.0 / (k + rank)
    return scores


def vector_literal(vector: list[float]) -> str:
    return "[" + ",".join(f"{value:.7f}" for value in vector) + "]"


class Retriever:
    def __init__(self, embedder: Embedder, config: RetrievalConfig | None = None) -> None:
        self._embedder = embedder
        self.config = config or RetrievalConfig()

    async def search(self, session: AsyncSession, query: str) -> RetrievalResult:
        query = query.strip()
        vector = (await self._embedder.embed([query]))[0]
        rows = (
            (
                await session.execute(
                    text(_VECTOR_SQL),
                    {"query": vector_literal(vector), "limit": self.config.candidate_k},
                )
            )
            .mappings()
            .all()
        )
        found: dict[UUID, ChunkRef] = {
            UUID(str(row["chunk_id"])): _ref(row, cosine=float(row["cosine"])) for row in rows
        }
        vector_ranking = [UUID(str(row["chunk_id"])) for row in rows]
        lexical_ranking: list[UUID] = []
        exact_match = False

        if self.config.mode == "hybrid":
            lexical_rows, exact_match = await self._lexical(session, query)
            for row in lexical_rows:
                chunk_id = UUID(str(row["chunk_id"]))
                lexical_ranking.append(chunk_id)
                if chunk_id in found:
                    found[chunk_id].lexical_rank = len(lexical_ranking)
                else:
                    found[chunk_id] = _ref(row, cosine=0.0, lexical_rank=len(lexical_ranking))

        scores = reciprocal_rank_fusion(vector_ranking, lexical_ranking)
        for chunk_id, ref in found.items():
            ref.score = scores.get(chunk_id, 0.0)
        ranked = sorted(found.values(), key=lambda ref: (-ref.score, -ref.cosine))

        # Релевантность — абсолютная величина, а не ранг: лучшая косинусная близость
        # плюс надбавка за полное лексическое совпадение двух содержательных слов
        # и более. Слияние рангов само по себе не отличает попадание от промаха —
        # и лексическое совпадение само по себе тоже, каким бы полным оно ни было.
        relevance = max((ref.cosine for ref in found.values()), default=0.0)
        if exact_match and len(content_tokens(query)) >= 2:
            relevance += LEXICAL_MATCH_BONUS
        return RetrievalResult(
            query=query,
            mode=self.config.mode,
            chunks=ranked[: self.config.top_k],
            relevance=round(max(0.0, relevance), 4),
            min_relevance=self.config.min_relevance,
        )

    async def _lexical(
        self, session: AsyncSession, query: str
    ) -> tuple[list[dict[str, Any]], bool]:
        """Чанки, совпадающие со всеми содержательными словами
        (точно), иначе чанки, совпадающие хотя бы с одним."""
        tokens = content_tokens(query)
        if not tokens:
            return [], False
        limit = self.config.candidate_k
        expression, params = and_tsquery(tokens)
        rows = [
            dict(row)
            for row in (
                await session.execute(
                    text(_LEXICAL_SQL.replace("{tsq}", expression)), {**params, "limit": limit}
                )
            )
            .mappings()
            .all()
        ]
        if rows:
            return rows, True
        expression, params = or_tsquery(tokens)
        rows = [
            dict(row)
            for row in (
                await session.execute(
                    text(_LEXICAL_SQL.replace("{tsq}", expression)), {**params, "limit": limit}
                )
            )
            .mappings()
            .all()
        ]
        return rows, False


def _ref(row: Any, *, cosine: float, lexical_rank: int | None = None) -> ChunkRef:
    return ChunkRef(
        chunk_id=UUID(str(row["chunk_id"])),
        doc_id=row["doc_id"],
        version=row["version"],
        position=row["position"],
        heading_path=list(row["heading_path"] or []),
        content=row["content"],
        cosine=cosine,
        lexical_rank=lexical_rank,
        score=0.0,
    )
