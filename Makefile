PYTHON ?= $(if $(wildcard ../.venv/Scripts/python.exe),../.venv/Scripts/python.exe,$(if $(wildcard .venv/bin/python),.venv/bin/python,python))
HOST ?= 127.0.0.1
PORT ?= 8000

.PHONY: run test lint mcp-stdio mcp-http

run:
	$(PYTHON) -m uvicorn backend.main:app --host $(HOST) --port $(PORT) --reload

test:
	$(PYTHON) -m pytest -v

lint:
	$(PYTHON) -m ruff check backend tests eval

mcp-stdio:
	$(PYTHON) -m backend.mcp_server --transport stdio

mcp-http:
	$(PYTHON) -m backend.mcp_server --transport streamable-http --host $(HOST) --port 8001
