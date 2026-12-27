#!/bin/sh
# То, что `make demo` запускает первым: токен демо, схему и индекс базы
# знаний. Ничто, что в них нуждается, не стартует, пока это не закончится.
set -eu

# Только если в .env.demo токен не задан, и создаётся один раз. Токен хранится в томе проекта
# — так он один и тот же для каждого сервиса и для каждого следующего запуска того же демо.
if [ -z "${ADMIN_TOKEN:-}" ] && [ ! -s /demo/admin_token ]; then
	umask 077
	python -c "import secrets; print(secrets.token_urlsafe(24))" > /demo/admin_token
fi

python -m app.bootstrap

python -m app.rag.ingest || {
	echo "The index could not be made. Is Ollama up on the host, and listening on all of its interfaces (OLLAMA_HOST=0.0.0.0)?"
	exit 1
}
