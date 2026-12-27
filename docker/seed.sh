#!/bin/sh
# То, что `make demo-seed` запускает внутри контейнера приложения: mock-сервисы демо
# возвращаются к своему семени. `docker compose exec` не проходит через entrypoint, поэтому
# токен читается здесь ещё раз — там же, где его читает каждый сервис демо (docker/migrate.sh).
set -eu

if [ -z "${ADMIN_TOKEN:-}" ] && [ -s /demo/admin_token ]; then
	ADMIN_TOKEN="$(cat /demo/admin_token)"
	export ADMIN_TOKEN
fi

exec python scripts/reset_seed.py
