FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1
WORKDIR /app

COPY pyproject.toml uv.lock .python-version ./
COPY apps ./apps
COPY packages ./packages
COPY scripts ./scripts
COPY seed ./seed
COPY config ./config
RUN uv sync --all-packages --frozen --no-dev

ENV PATH="/app/.venv/bin:$PATH"
ENV RAS_MODE=scripted \
    RAS_DB_PATH=/data/reliable.db \
    RAS_TRACE_DIR=/data/traces \
    RAS_COMMERCE_URL=http://commerce-mock:8001 \
    RAS_COMMERCE_DB=/tmp/seed-commerce.db

CMD ["sh", "-c", "python scripts/seed.py && sleep infinity"]
