# Dev convenience targets for SmartDesk AI.
# Assumes the project's own .venv (Windows layout: .venv/Scripts/python.exe).
# On macOS/Linux, override with: make VENV_PY=.venv/bin/python <target>
VENV_PY := .venv/Scripts/python.exe

.PHONY: install lint test eval index ui jira-mcp hybrid-demo clean

install:
	$(VENV_PY) -m pip install -e ".[dev,ui,mcp-server]"

lint:
	$(VENV_PY) -m pylint agent classification ingestion retrieval shared ticketing

test:
	$(VENV_PY) -m pytest

eval:
	$(VENV_PY) -m pytest tests/test_rag_eval.py -v

index:
	$(VENV_PY) -m ingestion.index_kb

ui:
	$(VENV_PY) -m chainlit run agent/chainlit_app.py -w

jira-mcp:
	$(VENV_PY) -m ticketing.mcp_server

hybrid-demo:
	$(VENV_PY) -m retrieval.hybrid_search

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
