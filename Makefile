PYTHON ?= python3

.PHONY: help install install-mace validate test audit summary build
help:
	@echo "NEB Fast (offline by default): install | install-mace | validate | test | audit | summary | build"
install:
	$(PYTHON) -m pip install -e '.[viz]'
install-mace:
	$(PYTHON) -m pip install -e '.[mace]'
validate:
	$(PYTHON) -m neb_fast example li-diffusion
test:
	$(PYTHON) -m unittest discover -s tests -v
audit:
	$(PYTHON) scripts/verify_reproduction.py
summary:
	$(PYTHON) scripts/summarize_results.py
build:
	$(PYTHON) -m build
