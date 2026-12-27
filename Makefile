UV ?= uv

.DEFAULT_GOAL := help

.PHONY: help setup lock sync dev test check deploy deploy-verbose clean serve

help: ## Show available commands
	@grep -E '^[a-zA-Z_-]+:.*##' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?##"}; {printf "  %-20s %s\n", $$1, $$2}'

setup: ## Sync a fresh environment (no lock expected to change)
	$(UV) sync --frozen

lock: ## Re-generate uv.lock after dependency changes
	$(UV) lock

sync: ## Sync the dev environment
	$(UV) sync

test: ## Run the test suite
	$(UV) run pytest

check: ## Run linters
	$(UV) run ruff check crowdveil tests app.py
	$(UV) run ruff format --check crowdveil tests app.py

serve: ## Local dev server (Modal ephemeral app, hot reload)
	$(UV) run modal serve app.py

deploy: ## Deploy to Modal (non-verbose logging)
	$(UV) run modal deploy app.py

deploy-verbose: ## Deploy with VERBOSE_LOGGING=1 (DEBUG-level structured logs)
	VERBOSE_LOGGING=1 $(UV) run modal deploy app.py

serve-local: ## Local FastAPI dev server (upload will 503 — needs Modal for GPU)
	$(UV) run uvicorn crowdveil.web:create_local_app --factory --host 0.0.0.0 --port 8000

clean: ## Remove the local venv and caches
	rm -rf .venv .pytest_cache .ruff_cache
