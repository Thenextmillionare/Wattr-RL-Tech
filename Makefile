SHELL := /bin/bash
PYTHON ?= .venv/bin/python

.PHONY: setup lint test smoke reproduce evaluate report demo verify

setup:
	python3 -m venv .venv
	.venv/bin/python -m pip install pip==26.2
	.venv/bin/python -m pip install -r requirements-lock.txt
	.venv/bin/python -m pip install -e . --no-deps --no-build-isolation

lint:
	.venv/bin/ruff check .

test:
	$(PYTHON) -m pytest

smoke:
	$(PYTHON) -m control_lab.train --config configs/smoke.json --seed 7 --output-dir artifacts/tmp/smoke
	$(PYTHON) -m control_lab.evaluate --config configs/smoke.json --checkpoint-dir artifacts/tmp/smoke --output artifacts/tmp/smoke/evaluation.csv

reproduce:
	bash scripts/reproduce.sh

evaluate:
	$(PYTHON) -m control_lab.evaluate --config configs/competition.json --checkpoint-dir artifacts/checkpoints --output artifacts/results/evaluation.csv

report:
	$(PYTHON) -m control_lab.report --results artifacts/results/evaluation.csv --training-dir artifacts/checkpoints --output artifacts/report

demo:
	$(PYTHON) -m control_lab.demo --checkpoint artifacts/checkpoints/ppo_seed7.pt --scenario latency --output artifacts/demo.gif

verify: lint test smoke
