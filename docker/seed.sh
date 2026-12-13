#!/bin/sh
# What `make demo-seed` runs inside the container of the application: the mock services of the
# demo, back to their seed. `docker compose exec` does not pass through the entrypoint, so the
# token is read here again — where every service of the demo reads it (docker/migrate.sh).
set -eu

if [ -z "${ADMIN_TOKEN:-}" ] && [ -s /demo/admin_token ]; then
	ADMIN_TOKEN="$(cat /demo/admin_token)"
	export ADMIN_TOKEN
fi

exec python scripts/reset_seed.py
