PYTHON ?= .venv/bin/python
SOURCES := setup.py generate integrations src tests scripts viewer/pack.py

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

# Stable ZIP timestamps for repeat builds of the same trusted wheel.
wheel: export SOURCE_DATE_EPOCH ?= 1797206400
wheel:
	$(PYTHON) -m build --wheel
	$(PYTHON) scripts/wheel_checksum.py
