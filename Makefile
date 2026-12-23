.PHONY: setup-mlx setup-cuda data precompute experiments qa ats app test test-e2e lint screenshots

PYTHON ?= .venv/bin/python

setup-mlx:
	uv venv --python 3.12 .venv
	uv pip install --python $(PYTHON) -r requirements-mlx.txt
	uv pip install --python $(PYTHON) -e .

setup-cuda:
	uv venv --python 3.12 .venv
	uv pip install --python $(PYTHON) torch --index-url https://download.pytorch.org/whl/cu124
	uv pip install --python $(PYTHON) -r requirements-cuda.txt
	uv pip install --python $(PYTHON) -e .

data:
	$(PYTHON) scripts/prepare_dataset.py

precompute:
	$(PYTHON) scripts/precompute_cache.py

experiments:
	$(PYTHON) scripts/run_experiments.py

qa:
	$(PYTHON) scripts/run_qa_benchmark.py

ats:
	$(PYTHON) scripts/run_ats_audit.py

app:
	$(PYTHON) -m streamlit run src/semantic_skill_explorer/app/streamlit_app.py

test:
	$(PYTHON) -m pytest -m "not e2e and not live_api"

test-e2e:
	$(PYTHON) -m pytest -m e2e

screenshots:
	$(PYTHON) scripts/capture_screenshots.py

lint:
	$(PYTHON) -m ruff check src tests scripts
