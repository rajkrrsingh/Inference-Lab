.PHONY: install format lint typecheck test check run

install:
	uv sync

format:
	uv run ruff format .
	uv run ruff check --fix .

lint:
	uv run ruff format --check .
	uv run ruff check .

typecheck:
	uv run mypy

test:
	uv run pytest --cov

check: lint typecheck test

run:
	uv run uvicorn main:app --reload
