"""Стирает кэш, чтобы следующий запрос снова заплатил за него: `make clean`.

    uv run python scripts/clean_cache.py              # embeddings and cached flag reads in Redis
    uv run python scripts/clean_cache.py --answers    # and the answers the evals replay from files

В Redis: эмбеддинги (`embed:*`, хранятся день) и копии флагов, которые читает
    каждый ход (`flags:cache:*`). Нарочно оставлены: счётчики лимитов частоты
    (`ratelimit:*`), блокировки диалогов (`lock:*`) и ключи идемпотентности
    сервисов (`idem:*`) — если их стереть, они пропустили бы то, что не пускают.

Ответы — это кэш повторов оценок, `evals/out/cache`: прогон спрашивает модель один раз, а дальше
    отвечает из файла. Другой промпт или другая модель — другой ключ, поэтому старые файлы занимают
    только место. Сотрите их, чтобы увидеть, во что обходится первый прогон по времени и деньгам.
"""

from __future__ import annotations

import argparse
import shutil
from collections.abc import Sequence
from pathlib import Path

from redis.asyncio import Redis

from app.config import Settings
from app.observability.logging import configure_logging
from app.rag.embeddings import CACHE_PREFIX
from app.runtime import run_async
from app.state.redis import FLAGS_PREFIX, create_redis

#: Что можно стереть в Redis, по префиксам. Всё остальное хранит то, что хранит.
PREFIXES = (CACHE_PREFIX, FLAGS_PREFIX)
BATCH = 500
ANSWERS = Path(__file__).resolve().parents[1] / "evals" / "out" / "cache"


async def drop(
    redis: Redis, prefixes: Sequence[str] = PREFIXES, *, batch: int = BATCH
) -> dict[str, int]:
    """Сколько ключей взял каждый префикс.

    Просмотр и удаление идут пакетами: `KEYS` занимала бы Redis всё время
    своей работы, а тысяча одиночных удалений занимала бы соединение.
    """
    dropped = {}
    for prefix in prefixes:
        keys: list[str] = []
        count = 0
        async for key in redis.scan_iter(match=f"{prefix}*", count=batch):
            keys.append(str(key))
            if len(keys) == batch:
                count += int(await redis.delete(*keys))
                keys.clear()
        dropped[prefix] = count + (int(await redis.delete(*keys)) if keys else 0)
    return dropped


def drop_answers(directory: Path) -> tuple[int, int]:
    """Файлы кэша повторов и сколько они занимали, удалены; ничего, если их нет."""
    files = [path for path in directory.rglob("*") if path.is_file()] if directory.is_dir() else []
    size = sum(path.stat().st_size for path in files)
    if files:
        shutil.rmtree(directory)
    return len(files), size


async def clean(*, answers: bool) -> list[str]:
    """Стереть то, о чём просят, и сообщить, сколько чего."""
    settings = Settings()
    lines = []
    if settings.redis_url:
        redis = create_redis(settings.redis_url)
        try:
            dropped = await drop(redis)
        finally:
            await redis.aclose()
        lines += [f"{prefix}*  {count}" for prefix, count in dropped.items()]
    else:
        lines.append("Redis is not configured: nothing is cached there")
    if answers:
        files, size = drop_answers(ANSWERS)
        lines.append(f"{ANSWERS}  {files} files, {size / 1_048_576:.1f} MB")
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Drop the caches of the application")
    parser.add_argument("--answers", action="store_true", help="also the answers the evals replay")
    args = parser.parse_args(argv)
    configure_logging("ERROR")
    for line in run_async(clean(answers=args.answers)):
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
