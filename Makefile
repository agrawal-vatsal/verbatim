.DEFAULT_GOAL := help
.PHONY: help setup install models sync test test-integration coverage typecheck lint fix format check \
        db-up db-down db-init db-check stats chat download ingest image clean \
        eval eval-extraction eval-reranking eval-synthesis eval-pipeline

RUN := uv run

help: ## List available commands
	@grep -E '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf "  \033[36m%-17s\033[0m %s\n", $$1, $$2}'

# --- Setup -------------------------------------------------------------------

setup: install db-up models ## Everything from a fresh clone: deps, Postgres, Ollama + models, transcripts, ingest
	@echo "Waiting for Postgres..."
	@for i in $$(seq 1 30); do $(RUN) python -m scripts.check_db >/dev/null 2>&1 && break; sleep 2; done
	$(MAKE) db-init download ingest
	@echo "✅ Setup done. Try: make chat"

models: ## Install/start Ollama natively (it needs the Mac GPU) and pull every model the code uses
	$(RUN) python -m scripts.setup_ollama

install: ## First-time setup: exact locked deps + .env from template
	uv sync --locked
	@test -f .env || { cp .env.example .env; echo "Created .env from .env.example (the defaults work with a local Ollama)."; }

sync: ## Sync the env with pyproject.toml (updates uv.lock if needed)
	uv sync

# --- Quality -----------------------------------------------------------------

test: ## Run the offline test suite with coverage (fails under 90%)
	$(RUN) pytest --cov

test-integration: ## DB tests against TEST_DATABASE_URL (a throwaway DB; tests write to it)
	@test -n "$$TEST_DATABASE_URL" || { echo "Set TEST_DATABASE_URL to a throwaway Postgres + pgvector database."; exit 1; }
	$(RUN) pytest tests/test_db_integration.py -v

coverage: ## HTML coverage report in htmlcov/
	$(RUN) pytest --cov --cov-report=html
	@echo "Open htmlcov/index.html"

typecheck: ## Type-check with mypy (strict)
	$(RUN) mypy .

lint: ## Lint with ruff
	$(RUN) ruff check .

fix: ## Auto-fix lint issues
	$(RUN) ruff check --fix .

format: ## Reformat code with ruff format
	$(RUN) ruff format .

check: lint typecheck test ## Lint + typecheck + tests (run before pushing)

# --- Database (Docker) -------------------------------------------------------

db-up: ## Start Postgres + pgvector on port 5433
	docker compose up -d

db-down: ## Stop Postgres (data volume is kept)
	docker compose down

db-init: ## Enable pgvector and apply all migrations
	$(RUN) python -m scripts.init_db
	$(RUN) python -m scripts.migrate

db-check: ## Verify DB connectivity
	$(RUN) python -m scripts.check_db

# --- App ---------------------------------------------------------------------

stats: ## Show the observability dashboard
	$(RUN) python -m scripts.stats

chat: ## Interactive chat (local models via Ollama; writes query_logs)
	$(RUN) python -m scripts.chat

download: ## Download transcripts listed in manifest.json
	$(RUN) python -m scripts.download_data

ingest: ## Embed (Ollama) and load downloaded PDFs
	$(RUN) python -m scripts.ingest_all

# --- Docker image ------------------------------------------------------------

image: ## Build the runtime image (verbatim:latest) and check no tests, evals or dev tools are in it
	docker build -t verbatim .
	docker run --rm --entrypoint sh verbatim -c 'for p in tests evals .env; do test ! -e $$p || { echo "$$p is in the image"; exit 1; }; done; \
		! python -c "import pytest" 2>/dev/null && python -c "import verbatim.graph, scripts.chat"'
	@echo "✅ verbatim:latest has the app and no tests"

# --- Evals (real local LLM calls via Ollama; never part of `check`) -----------

eval: eval-extraction eval-reranking eval-synthesis ## Run all component evals

eval-extraction: ## Eval query extraction
	$(RUN) python -m evals.extraction

eval-reranking: ## Eval the LLM reranker
	$(RUN) python -m evals.reranking

eval-synthesis: ## Eval cited answer synthesis
	$(RUN) python -m evals.synthesis

eval-pipeline: ## End-to-end eval against the DB (needs db-up + ingested data)
	$(RUN) python -m evals.pipeline

clean: ## Remove tool caches
	rm -rf .mypy_cache .pytest_cache .ruff_cache .coverage htmlcov
	find . -type d -name __pycache__ -not -path './.venv/*' -prune -exec rm -rf {} +
