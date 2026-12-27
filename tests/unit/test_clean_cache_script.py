"""Очиститель кэша удаляет кэши и ничего из того, что охраняет запрос."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from fnmatch import fnmatchcase
from pathlib import Path

from scripts.clean_cache import ANSWERS, drop, drop_answers


class Redis:
    """Что очистителю нужно от Redis: ключи, которые у него
    есть, со сканированием по шаблону и удалением партиями."""

    def __init__(self, keys: Sequence[str]) -> None:
        self.keys = set(keys)
        self.batches: list[int] = []

    async def scan_iter(self, *, match: str, count: int) -> AsyncIterator[str]:
        for key in sorted(self.keys):
            if fnmatchcase(key, match):
                yield key

    async def delete(self, *keys: str) -> int:
        self.batches.append(len(keys))
        for key in keys:
            self.keys.discard(key)
        return len(keys)


KEYS = [
    "embed:bge-m3:0a1b",
    "embed:bge-m3:2c3d",
    "embed:nomic:4e5f",
    "flags:cache:candidate",
    "ratelimit:ip:127.0.0.1",
    "ratelimit:conv:7f21",
    "lock:conv:7f21",
    "idem:refunds:9c41",
]


async def test_the_caches_go_and_what_guards_a_request_stays() -> None:
    redis = Redis(KEYS)

    dropped = await drop(redis)

    assert dropped == {"embed:": 3, "flags:cache:": 1}
    assert sorted(redis.keys) == [
        "idem:refunds:9c41",
        "lock:conv:7f21",
        "ratelimit:conv:7f21",
        "ratelimit:ip:127.0.0.1",
    ]


async def test_the_keys_are_deleted_in_batches_and_the_last_batch_too() -> None:
    keys = [f"embed:bge-m3:{number:04d}" for number in range(7)]
    redis = Redis([*keys, "flags:cache:shadow"])

    dropped = await drop(redis, batch=3)

    assert dropped == {"embed:": 7, "flags:cache:": 1}
    assert redis.batches == [3, 3, 1, 1]
    assert not redis.keys


async def test_an_empty_redis_is_fine() -> None:
    assert await drop(Redis([])) == {"embed:": 0, "flags:cache:": 0}


def test_the_answers_of_the_evals_are_removed_with_their_count_and_size(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    (cache / "ab").mkdir(parents=True)
    (cache / "ab" / "abcd.json").write_bytes(b"x" * 300)
    (cache / "cd" / "cdef.json").parent.mkdir()
    (cache / "cd" / "cdef.json").write_bytes(b"y" * 212)

    assert drop_answers(cache) == (2, 512)
    assert not cache.exists()
    assert drop_answers(cache) == (0, 0)


def test_the_answers_are_where_the_evals_put_them() -> None:
    assert ANSWERS.parts[-3:] == ("evals", "out", "cache")
