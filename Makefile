# Linux/macOS equivalent of scripts/run_all.ps1.  `make all` runs everything from a fresh clone.
# (On macOS the interactive viewer needs `mjpython` instead of python: `mjpython -m rdp.cli replay ...`.)
PY  := .venv/bin/python
RDP := .venv/bin/rdp

.PHONY: all setup test data convert validate snapshot evidence clean

all: setup test data convert validate snapshot evidence

setup:
	test -d .venv || python3 -m venv .venv
	$(PY) -m pip install -q -r requirements.txt
	$(PY) -m pip install -q -e .
	$(RDP) fetch-models

test:
	$(PY) -m pytest -q

data:
	$(RDP) download
	$(RDP) registry

convert:
	$(RDP) convert

validate:
	$(RDP) validate

snapshot:
	$(RDP) snapshot
	$(RDP) verify $$(ls snapshots | grep -E '^v[0-9]+$$' | sort -V | tail -1) --reproduce

evidence:
	$(PY) scripts/registry_evidence.py
	$(PY) scripts/resampling_evidence.py
	$(PY) scripts/validation_evidence.py
	$(PY) scripts/fk_evidence.py
	$(RDP) plot
	$(PY) scripts/make_review_checklist.py
	$(PY) scripts/make_results.py

clean:
	rm -rf data/unified data/reports data/fk
