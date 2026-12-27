"""Вернуть релиз назад: `make rollback target=prompts|index|variant to=<value>`.

Работает с базой данных независимо от того, запущено приложение или нет.

  target=prompts  to=<version>    every prompt runs at that version again
  target=index    to=<version>    every document of the knowledge base that has that version
                                  is served from it again; `to=previous` takes each document to
                                  the version before the one in service
  target=variant  to=stable       the candidate is out of service; its dialogues run stable
                                  from their next turn

`by=<name>` и `reason=<text>` идут в журнал вместе с ним.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from app.config import get_settings
from app.context import embedder_for
from app.integrations.tools import SupportTools
from app.llm.client import OpenAiCompatibleLlm
from app.observability.logging import configure_logging
from app.orchestrator.runtime import Runtime
from app.prompts import PromptRegistry
from app.rag.versions import IndexVersionError
from app.rollout.flags import FlagError, ReleaseFlags
from app.rollout.releases import Releases
from app.rollout.rollback import TARGETS, Rollback, Rolled
from app.rollout.variants import Variants, VariantsError
from app.runtime import run_async
from app.state.db import Database
from app.state.redis import FlagCache, create_redis
from app.state.repositories import Store

REFUSED = (FlagError, IndexVersionError, VariantsError)


async def take_back(args: argparse.Namespace) -> Rolled:
    """Собрать то, что есть у работающего процесса, ради его проверок, и вернуть релиз назад."""
    settings = get_settings()
    db = Database.connect(settings.database_url, pool_size=1)
    # С Redis работающее приложение узнаёт об изменении сразу; без него — через секунды.
    redis = create_redis(settings.redis_url) if settings.redis_url else None
    embedder = embedder_for(settings, redis)
    llm = OpenAiCompatibleLlm(settings)
    tools = SupportTools(settings.orders_service_url, settings.refunds_service_url)
    try:
        releases = Releases(
            Variants.load(),
            ReleaseFlags(db, FlagCache(redis) if redis is not None else None),
            # Ничего не вызывается: среда исполнения нужна, чтобы проверить, что
            # написанное способно провести ход, — как проверило бы приложение.
            Runtime(
                settings=settings,
                llm=llm,
                tools=tools,
                embedder=embedder,
                db=db,
                store=Store(db),
                prompts=PromptRegistry(),
            ),
        )
        return await Rollback(releases, by=args.by).run(args.target, args.to, reason=args.reason)
    finally:
        await llm.close()
        await tools.close()
        await embedder.close()
        if redis is not None:
            await redis.aclose()
        await db.dispose()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Take a release back")
    parser.add_argument("--target", choices=TARGETS, required=True)
    parser.add_argument("--to", required=True, help="a version, stable, or previous")
    parser.add_argument("--by", default="rollback", help="who asks for it; goes into the journal")
    parser.add_argument("--reason", default="", help="why; goes into the journal")
    args = parser.parse_args(argv)
    # Ответ — то, что печатает скрипт; строка в логе означает, что что-то пошло не так.
    configure_logging("ERROR")
    try:
        rolled = run_async(take_back(args))
    except REFUSED as error:
        print(f"rollback refused: {error}", file=sys.stderr)
        return 1
    print(rolled.said)
    for doc_id, version in rolled.moved:
        print(f"  {doc_id} v{version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
