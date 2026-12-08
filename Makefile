.PHONY: install test lint demo run check

install:
	python -m pip install -e ".[dev]"

test:
	pytest

lint:
	ruff check .
	ruff format --check .

demo:
	sentiment-agent run --demo

run:
	sentiment-agent run

check:
	sentiment-agent check
