PYTHON ?= .venv/bin/python
SOURCES := generate integrations src tests scripts viewer/pack.py

.PHONY: check lint test test-metal test-exporters wheel

check: lint test

lint:
	$(PYTHON) -m ruff check $(SOURCES)
	$(PYTHON) -m ruff format --check $(SOURCES)

test:
	$(PYTHON) -m pytest -q

test-metal:
	$(PYTHON) -m pytest -q -m metal

test-exporters:
	$(PYTHON) -m pytest -q -m exporters

wheel:
	$(PYTHON) -m build --wheel
