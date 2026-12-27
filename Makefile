.DEFAULT_GOAL := help
.PHONY: help install infra infra-down infra-reset obs obs-down migrate ingest pricing clients mocks app shadow dev \
        demo demo-logs demo-token demo-down demo-seed \
        test test-all lint format check eval eval-dry eval-h1 eval-h2 eval-h3 eval-compare eval-review traffic replay \
        rollback cleanup clean seed

# Три сервиса overlay-файла наблюдаемости и весь проект: базовый файл и overlay.
OBS := phoenix prometheus grafana
OBS_FILES := -f docker-compose.yml -f docker-compose.observability.yml
# Всё в контейнерах (`make demo`), и то же для остановки: когда
# названы все файлы, ни один сервис другого режима не остаётся сиротой.
DEMO_FILES := $(OBS_FILES) -f docker-compose.demo.yml
COMPOSE := docker compose $(DEMO_FILES)
DEMO := PROMETHEUS_CONFIG=prometheus-demo.yml $(COMPOSE)

help:
	@echo "install     поставить зависимости"
	@echo "infra       запустить Postgres и Redis (docker)"
	@echo "infra-down  остановить всё, включая demo; данные остаются"
	@echo "infra-reset остановить всё и стереть все данные, включая стек наблюдаемости"
	@echo "obs         запустить Phoenix, Prometheus и Grafana (docker)"
	@echo "obs-down    остановить эти три сервиса; данные остаются"
	@echo "migrate     создать схему базы"
	@echo "ingest      собрать индекс базы знаний из data/knowledge"
	@echo "pricing     прочитать цены роутера в config/pricing.yaml"
	@echo "mocks       запустить два mock-сервиса"
	@echo "app         запустить приложение на http://127.0.0.1:8000"
	@echo "shadow      запустить воркер тени: повторяет живые ходы на кандидате (порт 8003)"
	@echo "dev         одной командой: проверить инфраструктуру и запустить mock-сервисы, приложение и воркер тени; dev ARGS=--no-shadow"
	@echo "demo        всё в контейнерах, кроме Ollama; нужен .env.demo (копия .env.demo.example)"
	@echo "demo-token  токен этого запуска для входа в интерфейс оператора; demo-logs — что пишут приложение и воркер"
	@echo "demo-down   остановить приложение, воркер и mock-сервисы; остальное работает"
	@echo "demo-seed   вернуть mock-сервисы demo к семени"
	@echo "test        unit-тесты; test-all добавляет интеграционные и контрактные"
	@echo "seed        вернуть mock-сервисы к семени (заказы, возвраты, без сбоев); они должны быть запущены"
	@echo "lint        ruff check и проверка форматирования; check добавляет mypy"
	@echo "eval        прогнать golden set на настоящих моделях: eval ARGS=\"--arm no-rag --tag faq\""
	@echo "eval-dry    то же без модели, на кейсах с тегом rules"
	@echo "eval-h1..3  руки одной гипотезы, сначала stable; eval-compare first=<прогон> second=<прогон>"
	@echo "eval-review выборка для проверки человеком: eval-review run=<прогон> [read=1]"
	@echo "traffic     написать выдуманные диалоги: traffic ARGS=\"--count 60\""
	@echo "replay      отправить диалоги работающему приложению: replay ARGS=\"--family refund --limit 10\""
	@echo "rollback    откатить релиз: rollback target=prompts|index|variant to=<значение>"
	@echo "cleanup     что хранится слишком долго: показывает, что будет удалено; cleanup ARGS=--apply удаляет"
	@echo "clean       стереть кэши в Redis; с clean ARGS=--answers — ещё и ответы моделей"

install:
	uv sync --frozen

infra:
	docker compose up -d --wait

infra-down:
	$(COMPOSE) down --remove-orphans

# Здесь тоже названы все файлы. Остановленный контейнер overlay переживёт `down -v`
# базового файла и не сможет запуститься снова в сети, которая ушла вместе с ним.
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

# Mock-сервисы хранят то, что сделали диалоги, — в data/mock, от
# запуска к запуску. Это возвращает их к data/seed и снимает все сбои.
seed:
	uv run python scripts/reset_seed.py

# Ollama остаётся на хосте и должна слушать все свои интерфейсы: OLLAMA_HOST=0.0.0.0
demo:
	@test -f .env.demo || { echo "сначала скопируйте .env.demo.example в .env.demo"; exit 2; }
	@$(DEMO) up -d --build --wait --wait-timeout 300 || { \
		echo "Поднялось не всё. Логи:"; \
		echo "  make demo-logs   и   $(COMPOSE) logs --tail 40 migrate"; exit 1; }
	@echo "  диалог                 http://127.0.0.1:8000"
	@echo "  интерфейс оператора    http://127.0.0.1:8000/admin  — токен этого запуска: make demo-token"
	@echo "  трейсы                 http://127.0.0.1:6006   дашборды http://127.0.0.1:3000   метрики http://127.0.0.1:9090"

demo-logs:
	$(DEMO) logs -f --tail 40 app shadow

# Приложение создаёт токен при каждом запуске, если он не задан, и печатает его в свою консоль.
demo-token:
	@$(COMPOSE) logs app | grep ADMIN_TOKEN= | tail -1

# Только то, что добавляет demo-файл: Postgres, Redis и стек наблюдаемости остаются как были.
demo-down:
	docker compose -f docker-compose.yml -f docker-compose.demo.yml rm -sf app shadow orders-service refunds-service migrate

# Запускается внутри контейнера приложения, через docker/seed.sh: только там
# доступны mock-сервисы, и скрипт читает токен, который демо создало для них всех.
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

# ARGS передаются стенду как есть: `make eval ARGS="--arm no-rag --tag faq"`
eval:
	uv run python -m evals.runner $(ARGS)

# Без модели и по кейсам с тегом rules: так проверяется сам стенд.
# Без ключа и без затрат; нужны Postgres, Redis и Ollama.
eval-dry:
	uv run python -m evals.runner --no-model --tag rules $(ARGS)

# Руки одной гипотезы, сначала `stable`; потом их сравнивают попарно.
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

# Два прогона в evals/out, по кейсам, которые были в обоих.
eval-compare:
	@test -n "$(first)" -a -n "$(second)" || { echo "Использование: make eval-compare first=<прогон> second=<прогон>"; exit 2; }
	uv run python -m evals.compare "$(first)" "$(second)"

# Выборка для проверки человеком; read=1 читает обратно то, что заполнено.
eval-review:
	@test -n "$(run)" || { echo "Использование: make eval-review run=<прогон> [read=1]"; exit 2; }
	uv run python -m evals.review "$(run)" $(if $(read),--read)

# ARGS передаются скрипту как есть: `make replay ARGS="--family refund --limit 10"`
replay:
	uv run python scripts/replay.py $(ARGS)

traffic:
	uv run python scripts/generate_traffic.py $(ARGS)

# Работает независимо от того, запущено приложение или
# нет. by=<name> и reason=<text> попадают в журнал.
rollback:
	@test -n "$(target)" -a -n "$(to)" || { echo "Использование: make rollback target=prompts|index|variant to=<значение>"; exit 2; }
	uv run python scripts/rollback.py --target "$(target)" --to "$(to)" $(if $(by),--by "$(by)") $(if $(reason),--reason "$(reason)")

# Сообщает, что было бы удалено. Чтобы стереть: make cleanup ARGS=--apply
cleanup:
	uv run python scripts/cleanup.py $(ARGS)

clean:
	uv run python scripts/clean_cache.py $(ARGS)
