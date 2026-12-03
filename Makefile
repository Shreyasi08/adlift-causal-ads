.PHONY: setup sim design analyze report dashboard all test lint
PY = uv run python

setup:
	uv sync --all-extras

sim:
	$(PY) pipelines/run_simulation.py

design:
	$(PY) pipelines/run_design.py

analyze:
	$(PY) pipelines/run_phase1.py

report:
	$(PY) pipelines/run_report.py

dashboard:
	uv run streamlit run dashboard/app.py

all: sim design analyze report

test:
	uv run pytest -q

lint:
	uv run ruff check . && uv run ruff format --check .
