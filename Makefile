IMAGE ?= yubi-p2

.PHONY: run test local value seeds sample docker-test ui docker-ui

# One-command end-to-end run (build + evaluation + benchmark + sample valuations), ~1 min.
run:
	docker build -t $(IMAGE) . && docker run --rm -v $(CURDIR)/results:/app/results $(IMAGE)

# Same pipeline without Docker (Python 3.12 + `pip install -r requirements.txt`).
local:
	PYTHONPATH=src python -m valuation

test:
	PYTHONPATH=src python -m pytest

# Value your own bonds: make value INPUT=path/to/bonds.csv  (schema: README / src/valuation/io.py)
INPUT ?= data/sample_bonds.csv
value:
	PYTHONPATH=src python -m valuation value --input $(INPUT)

# 20-seed statistics (mean +/- std, paired tests); resumable, ~4 min.
seeds:
	PYTHONPATH=src python -m valuation multiseed --seeds 20

sample:
	PYTHONPATH=src python -m valuation make-sample --output data/sample_bonds.csv

docker-test:
	docker build -t $(IMAGE) . && docker run --rm $(IMAGE) python -m pytest

ui:
	PYTHONPATH=src python -m valuation ui

docker-ui:
	docker build -t $(IMAGE) . && docker run --rm -p 8000:8000 -v $(CURDIR)/results:/app/results $(IMAGE) python -m valuation ui --host 0.0.0.0 --port 8000
