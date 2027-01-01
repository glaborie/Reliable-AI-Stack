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
ENV RAS_COMMERCE_DB=/data/commerce.db
EXPOSE 8001

CMD ["uvicorn", "ras_commerce_mock.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8001"]
