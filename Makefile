.PHONY: check fix test

check: ## Check linting and formatting
	uv run ruff check .
	uv run ruff format --check .

fix: ## Fix autofixable linting and formatting errors
	uv run ruff check --fix .
	uv run ruff format .

test: ## Run unit tests
	uv run pytest tests/
