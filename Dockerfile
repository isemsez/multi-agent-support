# Один образ для всего написанного здесь на Python — приложение, воркер
# тени, два mock-сервиса, миграция с индексацией. Каждый запускается своей
# командой в docker-compose.demo.yml, и все — через docker/entrypoint.sh.
#
# Проект в образ не устанавливается: это рабочее дерево с зависимостями
# рядом, как и для `make dev`, а PYTHONPATH указывает на дерево.

FROM python:3.13-slim AS dependencies

COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /uvx /bin/
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never
WORKDIR /app

# То, что нужно коду, — перед кодом: lock-файл меняется гораздо реже, чем код.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-install-project --no-dev


FROM python:3.13-slim

ENV PYTHONPATH=/app \
    PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1
WORKDIR /app

RUN useradd --create-home --shell /usr/sbin/nologin support

COPY --from=dependencies /app/.venv ./.venv
COPY . .
RUN chmod 755 docker/entrypoint.sh docker/migrate.sh

# Что пишется при работе: состояние mock-сервисов, которое меняется во время демо, и токен
# интерфейса демо — в томе, смонтированном в /demo (docker/entrypoint.sh). Том поверх каталога
# образа стартует с его владельцем, поэтому оба каталога принадлежат пользователю сервисов.
RUN mkdir -p data/mock /demo && chown support data/mock /demo

USER support
EXPOSE 8000 8001 8002 8003
ENTRYPOINT ["docker/entrypoint.sh"]
CMD ["python", "-m", "app.server"]
