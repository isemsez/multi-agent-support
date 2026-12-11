"""Drops what was cached, so that the next request pays for it again: `make clean`.

    uv run python scripts/clean_cache.py              # embeddings and cached flag reads in Redis
    uv run python scripts/clean_cache.py --answers    # and the answers the evals replay from files

In Redis: the embeddings (`embed:*`, kept a day) and the copies of the flags that every turn
reads (`flags:cache:*`). Left alone on purpose: the counters of the rate limits (`ratelimit:*`),
the locks of the dialogues (`lock:*`) and the idempotency keys of the services (`idem:*`) —
dropped, they would let through what they keep out.

The answers are the replay cache of the evals, `evals/out/cache`: a run asks the model once and
is answered from a file afterwards. Another prompt or another model is another key, so the old
files cost only space; drop them to see what a first run costs in time and money.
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

#: What may be dropped in Redis, by prefix. Everything else keeps what it keeps.
PREFIXES = (CACHE_PREFIX, FLAGS_PREFIX)
BATCH = 500
ANSWERS = Path(__file__).resolve().parents[1] / "evals" / "out" / "cache"


async def drop(
    redis: Redis, prefixes: Sequence[str] = PREFIXES, *, batch: int = BATCH
) -> dict[str, int]:
    """How many keys each prefix took out.

    Scanned and deleted in batches: `KEYS` would hold Redis for as long as it runs, and a
    thousand single deletions would hold the line.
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
    """The files of the replay cache and how much they took, removed; nothing if there is none."""
    files = [path for path in directory.rglob("*") if path.is_file()] if directory.is_dir() else []
    size = sum(path.stat().st_size for path in files)
    if files:
        shutil.rmtree(directory)
    return len(files), size


async def clean(*, answers: bool) -> list[str]:
    """Drop what is asked for, and say how much of each."""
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
