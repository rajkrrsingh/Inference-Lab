.PHONY: audit install format lint typecheck test check run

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

audit:
	uv export --no-dev --no-emit-project --no-hashes -o /tmp/inference-lab-req.txt
	uvx pip-audit -r /tmp/inference-lab-req.txt --no-deps --disable-pip

run:
	uv run uvicorn main:app --reload
