"""Эмбеддинги текста: протокол, реализация на Ollama, детерминированная подставная модель и кэш."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Sequence
from typing import Protocol

import httpx2
from redis.asyncio import Redis
from redis.exceptions import RedisError

CACHE_PREFIX = "embed:"
CACHE_TTL_SECONDS = 24 * 3600
TOKEN = re.compile(r"[a-zа-яё0-9]+")
# Грубая основа слова: этого хватает, чтобы сопоставить
# «возврат» с «возврата» и «товар» с «товаром».
STEM_LENGTH = 5


class EmbeddingError(RuntimeError):
    """Поставщик эмбеддингов упал или вернул что-то непригодное."""


class Embedder(Protocol):
    model: str
    dimension: int

    async def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


def cache_key(model: str, text: str) -> str:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return f"{CACHE_PREFIX}{model}:{digest}"


def tokenize(text: str) -> list[str]:
    return [token[:STEM_LENGTH] for token in TOKEN.findall(text.lower())]


def normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return vector
    return [value / norm for value in vector]


class EmbeddingCache:
    """Сперва память процесса, потом Redis. Любая проблема Redis — промах кэша."""

    def __init__(self, redis: Redis | None = None, ttl_seconds: int = CACHE_TTL_SECONDS) -> None:
        self._redis = redis
        self._ttl_seconds = ttl_seconds
        self._memory: dict[str, list[float]] = {}

    async def get(self, model: str, text: str) -> list[float] | None:
        key = cache_key(model, text)
        if key in self._memory:
            return self._memory[key]
        if self._redis is None:
            return None
        try:
            raw = await self._redis.get(key)
        except RedisError:
            return None
        if raw is None:
            return None
        try:
            vector = json.loads(raw)
        except ValueError:
            return None
        self._memory[key] = vector
        return vector

    async def put(self, model: str, text: str, vector: list[float]) -> None:
        key = cache_key(model, text)
        self._memory[key] = vector
        if self._redis is None:
            return
        with contextlib.suppress(RedisError):
            await self._redis.set(key, json.dumps(vector), ex=self._ttl_seconds)


class OllamaEmbedder:
    """`bge-m3` через родной эндпоинт Ollama `/api/embed` — работает на CPU ноутбука."""

    def __init__(
        self,
        base_url: str,
        model: str = "bge-m3",
        dimension: int = 1024,
        *,
        timeout_seconds: float = 60.0,
        batch_size: int = 16,
        cache: EmbeddingCache | None = None,
        client: httpx2.AsyncClient | None = None,
    ) -> None:
        self.model = model
        self.dimension = dimension
        self._url = base_url.rstrip("/") + "/api/embed"
        self._batch_size = batch_size
        self._cache = cache or EmbeddingCache()
        self._client = client or httpx2.AsyncClient(timeout=httpx2.Timeout(timeout_seconds))

    async def close(self) -> None:
        await self._client.aclose()

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: dict[int, list[float]] = {}
        pending: list[int] = []
        for index, text in enumerate(texts):
            cached = await self._cache.get(self.model, text)
            if cached is None:
                pending.append(index)
            else:
                vectors[index] = cached
        for start in range(0, len(pending), self._batch_size):
            batch = pending[start : start + self._batch_size]
            embedded = await self._call([texts[index] for index in batch])
            for index, vector in zip(batch, embedded, strict=True):
                vectors[index] = vector
                await self._cache.put(self.model, texts[index], vector)
        return [vectors[index] for index in range(len(texts))]

    async def _call(self, batch: list[str]) -> list[list[float]]:
        try:
            response = await self._client.post(
                self._url, json={"model": self.model, "input": batch}
            )
        except httpx2.HTTPError as error:
            raise EmbeddingError(f"Ollama is unavailable: {error}") from None
        if response.status_code != 200:
            raise EmbeddingError(f"Ollama answered {response.status_code}: {response.text[:200]}")
        try:
            vectors = [
                [float(value) for value in vector] for vector in response.json()["embeddings"]
            ]
        except (TypeError, ValueError, KeyError):
            raise EmbeddingError("Ollama returned an unexpected response") from None
        if len(vectors) != len(batch):
            raise EmbeddingError(f"Ollama returned {len(vectors)} vectors for {len(batch)} texts")
        if any(len(vector) != self.dimension for vector in vectors):
            raise EmbeddingError(f"Expected {self.dimension} dimensions")
        return vectors


#: Насколько похожи два текста, у которых нет ни одной общей основы. Настоящая
#: модель держит несвязанные тексты на 0.25–0.40, а связанные — на 0.64–0.78
#: (bge-m3, на этой базе знаний). Без этого подставная модель держала бы каждую
#: пару в одной узкой полосе, и порог означал бы в тесте не то, что в прогоне.
UNRELATED = 0.35


class FakeEmbedder:
    """Детерминированный хэшированный набор основ с частью, общей для всех
    текстов: похожие тексты получают похожие векторы — и всё это без модели."""

    model = "fake-embedder"
    dimension = 1024

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.vector(text) for text in texts]

    def vector(self, text: str) -> list[float]:
        counts = Counter(tokenize(text))
        result = [0.0] * self.dimension
        for stem, count in counts.items():
            bucket = int(hashlib.md5(stem.encode("utf-8")).hexdigest(), 16) % (self.dimension - 1)
            result[bucket] += 1.0 + math.log(count)
        # Последняя компонента одинакова у всех текстов. После нормализации косинусная
        # близость двух текстов с общей основой на `UNRELATED` выше, чем у двух без общей.
        length = math.sqrt(sum(value * value for value in result))
        result[-1] = length * math.sqrt(UNRELATED / (1 - UNRELATED))
        return normalize(result)
