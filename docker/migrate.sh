#!/bin/sh
# What `make demo` runs first: the token of the demo, the schema, and the index of the knowledge
# base. Nothing that needs them starts before this has finished.
set -eu

# Only when none is set in .env.demo, and once: the token is kept in the volume of the project,
# so that it is the same for every service and for every later start of the same demo.
if [ -z "${ADMIN_TOKEN:-}" ] && [ ! -s /demo/admin_token ]; then
	umask 077
	python -c "import secrets; print(secrets.token_urlsafe(24))" > /demo/admin_token
fi

python -m app.bootstrap

python -m app.rag.ingest || {
	echo "The index could not be made. Is Ollama up on the host, and listening on all of its interfaces (OLLAMA_HOST=0.0.0.0)?"
	exit 1
}
