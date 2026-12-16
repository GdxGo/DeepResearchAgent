FROM python:3.13-slim

WORKDIR /app
COPY --from=ghcr.io/astral-sh/uv:0.9.18 /uv /uvx /bin/
COPY pyproject.toml uv.lock README.md ./
ARG WITH_EMBEDDING=0
RUN --mount=type=cache,target=/root/.cache/uv \
    if [ "$WITH_EMBEDDING" = "1" ]; then uv sync --frozen --no-dev --no-install-project --extra embedding; \
    else uv sync --frozen --no-dev --no-install-project; fi
COPY src ./src
COPY alembic.ini ./
COPY migrations ./migrations
RUN --mount=type=cache,target=/root/.cache/uv \
    if [ "$WITH_EMBEDDING" = "1" ]; then uv sync --frozen --no-dev --extra embedding; \
    else uv sync --frozen --no-dev; fi

ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8000
CMD ["uvicorn", "deep_research_agent.api:app", "--host", "0.0.0.0", "--port", "8000"]

