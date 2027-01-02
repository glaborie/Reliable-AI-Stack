set shell := ["bash", "-euo", "pipefail", "-c"]
export RAS_DB_PATH := env_var_or_default("RAS_DB_PATH", "data/reliable.db")
export RAS_TRACE_DIR := env_var_or_default("RAS_TRACE_DIR", "data/traces")
export RAS_COMMERCE_DB := env_var_or_default("RAS_COMMERCE_DB", "data/commerce.db")
trace_dir := env_var_or_default("RAS_TRACE_DIR", "data/traces")
commerce_port := env_var_or_default("COMPOSE_COMMERCE_PORT", "8001")

bootstrap:
    uv sync --all-packages
    just seed

seed:
    uv run python scripts/seed.py

demo-route:
    uv run python scripts/demo_route.py

trace-view run_id:
    uv run --project "{{justfile_directory()}}" ras-view "{{trace_dir}}/{{run_id}}.jsonl" -o trace.html

evals *args:
    uv run --project "{{justfile_directory()}}" ras-eval {{args}}

up:
    docker compose -f infra/docker/compose.yaml up -d --build

down:
    docker compose -f infra/docker/compose.yaml down -v

demo:
    uv run --project "{{justfile_directory()}}" python scripts/demo.py --commerce-port "{{commerce_port}}"

test:
    uv run pytest

lint:
    uv run ruff check .
    uv run pyright
