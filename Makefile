PYTHON ?= python

.PHONY: train lint format clean

train:
	$(PYTHON) -m src.train
