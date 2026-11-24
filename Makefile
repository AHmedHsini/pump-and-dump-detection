# Sous Windows sans `make`, utiliser directement : python run_all.py
PY ?= python

.PHONY: all data partie1 partie2 notebooks clean test

all: data-full notebooks

data:
	$(PY) data/download_data.py

data-full:
	$(PY) data/download_data.py --full

partie1:
	$(PY) run_all.py --no-download --partie 1

partie2:
	$(PY) run_all.py --no-download --partie 2

notebooks:
	$(PY) run_all.py --no-download

clean:
	rm -rf data/processed/* results/partie1_expertise results/partie2_modelisation

test:
	python -m pytest -q tests
