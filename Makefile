.PHONY: ingest eval serve api ui lint test docs-change docs-change-dry

# ---- Ingestion -------------------------------------------------------
ingest:
	python -m netdocs ingest

# ---- Evaluation (retrieval metrics only — no LLM calls) ---------------
eval:
	python -m netdocs eval

# ---- API server -------------------------------------------------------
#  `api` is the canonical target; `serve` is kept as an alias.
api:
	uvicorn netdocs.api.main:app --reload --port 8000

serve: api

# ---- Streamlit UI -----------------------------------------------------
#  Reads NETDOCS_API_URL from the environment (default: http://localhost:8000).
ui:
	streamlit run src/netdocs/ui/app.py

# ---- Tests ------------------------------------------------------------
test:
	pytest tests/ -v --cov=src/netdocs --cov-report=term-missing

# ---- Lint -------------------------------------------------------------
lint:
	python -m py_compile src/netdocs/**/*.py && echo "Syntax OK"

# ---- Change-to-docs agent -------------------------------------------
#  Drafts a change note for the latest config commit (one claude -p call),
#  checks it with Vale and asks you to approve. COMMIT=<rev> to pick another.
COMMIT ?= HEAD
docs-change:
	python -m netdocs docs-from-change --commit $(COMMIT)

#  Same, but stops before calling Claude: shows the docs found and the prompt.
docs-change-dry:
	python -m netdocs docs-from-change --commit $(COMMIT) --dry-run
