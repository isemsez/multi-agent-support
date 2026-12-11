#!/bin/sh
# Every service of the demo image starts through here.
#
# The admin token of a demo is made once, before any service starts (docker/migrate.sh), when
# none is set, and kept in a volume of the project. Every service that asks for the token reads
# it here: the application at its console, and the mock services behind it — they take no chaos
# from a token they do not know. It is printed to the console, where the one who started the
# demo reads it (`make demo-token`), and never logged.
set -eu

if [ -z "${ADMIN_TOKEN:-}" ] && [ -s /demo/admin_token ]; then
	ADMIN_TOKEN="$(cat /demo/admin_token)"
	export ADMIN_TOKEN
	echo "  ADMIN_TOKEN=${ADMIN_TOKEN}"
fi

exec "$@"
