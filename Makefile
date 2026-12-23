# Makefile for Rebuilding Paper, Figures, Tables, Numbers, and QA Checks

PYTHON = python
TECTONIC = ./bin/tectonic/tectonic.exe

.PHONY: all paper numbers figures tables lint clean

all: paper

numbers:
	$(PYTHON) scripts/make_paper_numbers.py

tables:
	$(PYTHON) scripts/make_paper_tables.py

figures:
	$(PYTHON) scripts/make_paper_figures.py

lint:
	$(PYTHON) scripts/lint_paper.py
	$(PYTHON) scripts/lint_report.py

compile: numbers tables figures lint
	$(TECTONIC) paper/main.tex

paper: compile
	@echo "Paper generated successfully: paper/main.pdf"

clean:
	rm -rf paper/figures/*.pdf paper/tables/*.tex paper/numbers.tex paper/main.pdf
