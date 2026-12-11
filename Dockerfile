# One image for everything written in Python here — the application, the shadow worker, the two
# mock services, and the migration with the indexing — each started with a command of its own
# in docker-compose.demo.yml, and every one of them through docker/entrypoint.sh.
#
# The project is not installed into the image: it is the working tree with its dependencies
# beside it, as it is for `make dev`, and PYTHONPATH points at the tree.

FROM python:3.13-slim AS dependencies

COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /uvx /bin/
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never
WORKDIR /app

# What the code needs, before the code: the lock file changes far less often than the code does.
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

# What is written at run: the state of the mock services, which a demo changes; and the admin
# token of a demo, in a volume mounted at /demo (docker/entrypoint.sh). A volume mounted over a
# directory of the image starts with its owner, so both belong to the user of the services.
RUN mkdir -p data/mock /demo && chown support data/mock /demo

USER support
EXPOSE 8000 8001 8002 8003
ENTRYPOINT ["docker/entrypoint.sh"]
CMD ["python", "-m", "app.server"]
