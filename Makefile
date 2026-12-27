PYTHON_VERSION ?= 3.12
VENV := .venv
PY := $(VENV)/bin/python

.PHONY: install test lint run fetch-models download analyze samples tune evaluate build up smoke clean

install:
	uv venv --python $(PYTHON_VERSION) $(VENV)
	uv pip install --python $(PY) -e ".[dev]"

test:
	$(PY) -m pytest

lint:
	$(VENV)/bin/ruff check src tests scripts

run:
	$(PY) -m uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

# --- Data and pipeline ---
fetch-models:
	$(PY) scripts/fetch_models.py

download:
	$(PY) scripts/download_data.py --dataset middlebury --scenes all-training

analyze:
	$(PY) scripts/analyze_data.py

samples:
	$(PY) scripts/build_samples.py

tune:
	$(PY) scripts/tune.py

evaluate:
	$(PY) scripts/evaluate.py

# --- Deployment ---
build:
	docker build -t stereoscope:latest .

up:
	docker compose up --build -d

smoke:
	bash scripts/smoke_test.sh

clean:
	rm -rf .pytest_cache .ruff_cache outputs/jobs
