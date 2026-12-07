.PHONY: install lint test eval portal up down

install:
	pip install -e ".[dev]"

lint:
	ruff check src tests

test:
	pytest -v

eval:
	python -m copilot.evaluation.run_eval --strict --output artifacts/eval_report.json

portal:
	python -m copilot.docs_portal.build_portal --output site

up:
	docker compose up --build -d

down:
	docker compose down -v
