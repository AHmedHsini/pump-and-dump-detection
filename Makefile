# `make all` = `python run_all.py` : une seule implémentation de la chaîne (Windows sans make : python run_all.py).
# Étapes : data (--full) -> tf1 (env. conda séparé snn_tf1) -> mapping (coin2id_a1.csv) -> notebooks -> figures.
PY ?= python

.PHONY: all data tf1 mapping notebooks figures partie1 partie2 clean test

all:
	$(PY) run_all.py

data:
	$(PY) run_all.py --steps data

tf1:
	$(PY) run_all.py --steps tf1

mapping:
	$(PY) run_all.py --steps mapping

notebooks:
	$(PY) run_all.py --steps notebooks

figures:
	$(PY) run_all.py --steps figures

partie1:
	$(PY) run_all.py --partie 1

partie2:
	$(PY) run_all.py --partie 2

clean:
	rm -rf data/processed/* results/partie1_expertise results/partie2_modelisation

test:
	$(PY) -m pytest -q tests
