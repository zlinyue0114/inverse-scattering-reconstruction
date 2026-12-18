PY ?= python3
export PYTHONPATH := src:experiments

.PHONY: help install test lint dictionary experiments figures all clean

help:
	@echo "install      install the package and its development extras"
	@echo "test         run the test suite"
	@echo "lint         run ruff"
	@echo "dictionary   render data/dictionary.npz (216 renders, a few minutes)"
	@echo "experiments  run E1-E4 and write results/*.json"
	@echo "figures      rebuild figures/ from results/"
	@echo "all          dictionary, experiments, figures"

install:
	$(PY) -m pip install -e ".[dev,figures]"

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check src tests experiments
	$(PY) -m ruff format --check src tests experiments

dictionary:
	$(PY) -c "import sys; sys.path.insert(0,'experiments'); from _common import get_dictionary; get_dictionary(rebuild=True)"

experiments:
	$(PY) experiments/e1_recovery.py
	$(PY) experiments/e2_degeneracy.py
	$(PY) experiments/e3_envelope.py
	$(PY) experiments/e4_calibration_bias.py

figures:
	$(PY) experiments/make_figures.py

all: dictionary experiments figures

clean:
	rm -rf .pytest_cache **/__pycache__
