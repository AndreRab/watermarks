.PHONY: run install build

HOST ?= 127.0.0.1
PORT ?= 8000
HF_HUB_DISABLE_XET ?= 1

run: build
	HF_HUB_DISABLE_XET=$(HF_HUB_DISABLE_XET) uv run --locked uvicorn api.app:app --host $(HOST) --port $(PORT)

install:
	uv sync --locked --inexact
	npm --prefix web ci --include=dev

build: install
	npm --prefix web run build
