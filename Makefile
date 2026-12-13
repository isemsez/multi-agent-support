.DEFAULT_GOAL := help
.PHONY: help install infra infra-down infra-reset obs obs-down migrate ingest pricing clients mocks app shadow dev \
        demo demo-logs demo-token demo-down demo-seed \
        test test-all lint format check eval eval-dry eval-h1 eval-h2 eval-h3 eval-compare eval-review traffic replay \
        rollback cleanup clean seed

# The three services of the observability overlay, and the whole project: base file and overlay.
OBS := phoenix prometheus grafana
OBS_FILES := -f docker-compose.yml -f docker-compose.observability.yml
# Everything in containers (`make demo`), and the same for stopping: with every file named, no
# service of another mode is left out as an orphan.
DEMO_FILES := $(OBS_FILES) -f docker-compose.demo.yml
COMPOSE := docker compose $(DEMO_FILES)
DEMO := PROMETHEUS_CONFIG=prometheus-demo.yml $(COMPOSE)

help:
	@echo "install     install dependencies"
	@echo "infra       start Postgres and Redis (docker)"
	@echo "infra-down  stop everything, the demo included, keeping what it stored"
	@echo "infra-reset stop everything and drop all data, the observability stack included"
	@echo "obs         start Phoenix, Prometheus and Grafana (docker)"
	@echo "obs-down    stop those three, keeping what they stored"
	@echo "migrate     create the database schema"
	@echo "ingest      build the RAG index from data/knowledge"
	@echo "pricing     read the router's prices into config/pricing.yaml"
	@echo "mocks       start the two mock services"
	@echo "app         start the app on http://127.0.0.1:8000"
	@echo "shadow      start the shadow worker: live turns replayed on the candidate (port 8003)"
	@echo "dev         infra check, mocks, app and shadow worker in one command; dev ARGS=--no-shadow"
	@echo "demo        everything in containers except Ollama; needs .env.demo (copy .env.demo.example)"
	@echo "demo-token  the admin token of this run; demo-logs what app and worker write"
	@echo "demo-down   stop the app, the worker and the mock services; the rest keeps running"
	@echo "demo-seed   the same inside the demo: return its mock services to their seed"
	@echo "test        unit tests; test-all adds integration and contract"
	@echo "seed        return the mock services to their seed (orders, refunds, no faults); needs them running"
	@echo "lint        ruff check and format check; check adds mypy"
	@echo "eval        run the golden set on real models: eval ARGS=\"--arm no-rag --tag faq\""
	@echo "eval-dry    the same without a model, on the cases the keyword rules carry"
	@echo "eval-h1..3  the arms of one hypothesis, stable first; eval-compare first=<run> second=<run>"
	@echo "eval-review the sample a person checks: eval-review run=<run> [read=1]"
	@echo "traffic     write made-up dialogues: traffic ARGS=\"--count 60\""
	@echo "replay      send dialogues to the running app: replay ARGS=\"--family refund --limit 10\""
	@echo "rollback    take a release back: rollback target=prompts|index|variant to=<value>"
	@echo "cleanup     what has been kept too long: says what would go; cleanup ARGS=--apply erases"
	@echo "clean       drop the Redis caches; clean ARGS=--answers adds the answers of the models"

install:
	uv sync --frozen

infra:
	docker compose up -d --wait

infra-down:
	$(COMPOSE) down --remove-orphans

# With every file named. A stopped container of the overlay outlives `down -v` of the base file,
# and cannot be started again on the network that went with it.
infra-reset:
	$(COMPOSE) down -v --remove-orphans

obs:
	docker compose $(OBS_FILES) up -d --wait $(OBS)

obs-down:
	docker compose $(OBS_FILES) stop $(OBS)

migrate:
	uv run python -m app.bootstrap

ingest:
	uv run python -m app.rag.ingest

pricing:
	uv run python scripts/sync_pricing.py

clients:
	uv run python scripts/generate_clients.py

mocks:
	uv run python scripts/run_mocks.py

app:
	uv run python -m app.server

shadow:
	uv run python -m app.rollout.worker

dev:
	uv run python scripts/dev.py $(ARGS)

# The mock services keep what the dialogues did — in data/mock, from one start to the next.
# This takes them back to data/seed and takes every fault out.
seed:
	uv run python scripts/reset_seed.py

# Ollama stays on the host and must listen on all of its interfaces: OLLAMA_HOST=0.0.0.0
demo:
	@test -f .env.demo || { echo "copy .env.demo.example to .env.demo first"; exit 2; }
	@$(DEMO) up -d --build --wait --wait-timeout 300 || { \
		echo "Not everything came up. What was written:"; \
		echo "  make demo-logs   and   $(COMPOSE) logs --tail 40 migrate"; exit 1; }
	@echo "  chat        http://127.0.0.1:8000"
	@echo "  console     http://127.0.0.1:8000/admin  — the token of this run: make demo-token"
	@echo "  traces      http://127.0.0.1:6006   dashboards http://127.0.0.1:3000   metrics http://127.0.0.1:9090"

demo-logs:
	$(DEMO) logs -f --tail 40 app shadow

# The application makes a token at every start when none is set, and prints it to its console.
demo-token:
	@$(COMPOSE) logs app | grep ADMIN_TOKEN= | tail -1

# Only what the demo file adds: Postgres, Redis and the observability stack stay as they were.
demo-down:
	docker compose -f docker-compose.yml -f docker-compose.demo.yml rm -sf app shadow orders-service refunds-service migrate

# Run inside the application's container, through docker/seed.sh: only there the mock services
# are reachable, and the script reads the token the demo made for all of them.
demo-seed:
	docker compose -f docker-compose.yml -f docker-compose.demo.yml exec -T app sh docker/seed.sh

test:
	uv run pytest -m "not integration and not contract and not e2e"

test-all:
	uv run pytest

lint:
	uv run ruff check app mocks evals scripts tests migrations
	uv run ruff format --check app mocks evals scripts tests migrations

format:
	uv run ruff format app mocks evals scripts tests migrations

check: lint
	uv run mypy

# ARGS go to the runner as they are: make eval ARGS="--arm no-rag --tag faq"
eval:
	uv run python -m evals.runner $(ARGS)

# Without a model, over the cases the keyword rules carry: is the harness itself sound.
# No key, no cost; needs Postgres, Redis and Ollama.
eval-dry:
	uv run python -m evals.runner --no-model --tag rules $(ARGS)

# The arms of one hypothesis, `stable` first, to be compared two by two afterwards.
eval-h1:
	uv run python -m evals.runner --arm stable
	uv run python -m evals.runner --arm no-rag

eval-h2:
	uv run python -m evals.runner --arm stable
	uv run python -m evals.runner --arm router-large
	uv run python -m evals.runner --arm large-always

eval-h3:
	uv run python -m evals.runner --arm stable
	uv run python -m evals.runner --arm vector

# Two runs under evals/out, over the cases they both ran.
eval-compare:
	@test -n "$(first)" -a -n "$(second)" || { echo "usage: make eval-compare first=<run> second=<run>"; exit 2; }
	uv run python -m evals.compare "$(first)" "$(second)"

# The sample for a person to check; read=1 reads back what was filled in.
eval-review:
	@test -n "$(run)" || { echo "usage: make eval-review run=<run> [read=1]"; exit 2; }
	uv run python -m evals.review "$(run)" $(if $(read),--read)

# ARGS go to the script as they are: make replay ARGS="--family refund --limit 10"
replay:
	uv run python scripts/replay.py $(ARGS)

traffic:
	uv run python scripts/generate_traffic.py $(ARGS)

# Works whether the application runs or not. by=<name> and reason=<text> go into the journal.
rollback:
	@test -n "$(target)" -a -n "$(to)" || { echo "usage: make rollback target=prompts|index|variant to=<value>"; exit 2; }
	uv run python scripts/rollback.py --target "$(target)" --to "$(to)" $(if $(by),--by "$(by)") $(if $(reason),--reason "$(reason)")

# Says what would go. To erase it: make cleanup ARGS=--apply
cleanup:
	uv run python scripts/cleanup.py $(ARGS)

clean:
	uv run python scripts/clean_cache.py $(ARGS)
