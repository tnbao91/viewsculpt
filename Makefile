PYTHON ?= .venv/bin/python
SOURCES := generate integrations src tests benchmarks scripts viewer/pack.py

.PHONY: check lint test regression wheel

check: lint test

lint:
	$(PYTHON) -m ruff check $(SOURCES)
	$(PYTHON) -m ruff format --check $(SOURCES)
	$(PYTHON) scripts/catalog.py --check

test:
	$(PYTHON) -m pytest -q

regression:
	VIEWSCULPT_BENCH=1 $(PYTHON) -m pytest -q

wheel:
	$(PYTHON) -m build --wheel

DATASET ?= .runtime/regression/regression-v1.zip
.PHONY: catalog dataset verify-dataset regression-isolated

catalog:
	$(PYTHON) scripts/catalog.py

dataset:
	$(PYTHON) scripts/dataset.py pack --archive "$(DATASET)"

verify-dataset:
	$(PYTHON) scripts/dataset.py verify --archive "$(DATASET)"

regression-isolated:
	$(PYTHON) scripts/dataset.py run --archive "$(DATASET)"

.PHONY: workspace
workspace:
	$(PYTHON) scripts/workspace.py
