set shell := ["bash", "-euo", "pipefail", "-c"]

bootstrap:
    uv sync --all-packages
    just seed

seed:
    uv run python scripts/seed.py

demo-route:
    uv run python scripts/demo_route.py

test:
    uv run pytest

lint:
    uv run ruff check .
    uv run pyright
