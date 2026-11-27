# Works with Docker or Podman.
CONTAINER ?= $(shell command -v docker || command -v podman)
PYTHON ?= python3
VENV ?= .venv
BIN := $(VENV)/bin
DB_CONTAINER ?= amcp-db
DB_IMAGE ?= postgres:17
DB_VOLUME ?= amcp-pgdata

.PHONY: install db-up db-down seed test test-all lint eval serve mcp-config

install: ## create the virtualenv and install the package with dev tools
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install -e ".[dev]"

db-up: ## start Postgres 17 on localhost:5435 (idempotent)
	@if $(CONTAINER) container inspect $(DB_CONTAINER) >/dev/null 2>&1; then \
		$(CONTAINER) start $(DB_CONTAINER) >/dev/null; \
	else \
		$(CONTAINER) run -d --name $(DB_CONTAINER) \
			-e POSTGRES_USER=amcp -e POSTGRES_PASSWORD=amcp -e POSTGRES_DB=amcp \
			-p 5435:5432 -v $(DB_VOLUME):/var/lib/postgresql/data $(DB_IMAGE) >/dev/null; \
	fi
	@until $(CONTAINER) exec $(DB_CONTAINER) pg_isready -U amcp -d amcp >/dev/null 2>&1; do sleep 1; done
	@echo "Postgres is ready on localhost:5435"

db-down: ## stop the database container (data stays in the volume)
	-$(CONTAINER) stop $(DB_CONTAINER)

seed: ## generate the company, load schema saas and create the read-only role
	$(BIN)/amcp seed

test: ## unit tests (no database, no LLM)
	$(BIN)/pytest

test-all: ## unit and integration tests (needs db-up)
	$(BIN)/pytest -m ""

lint: ## ruff checks and formatting
	$(BIN)/ruff check src tests
	$(BIN)/ruff format --check src tests

eval: ## agent eval with the local Claude Code CLI; results go to evals/results
	$(BIN)/amcp eval questions
	$(BIN)/amcp eval attacks

serve: ## MCP server on stdio
	$(BIN)/amcp serve

mcp-config: ## print an MCP client config for Claude Desktop / Claude Code
	$(BIN)/amcp mcp-config
