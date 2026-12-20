# Runtime image: the app and its runtime dependencies only. Tests, evals and dev tools stay out
# (.dockerignore keeps them out of the build context; `make image` checks the result).
FROM python:3.13-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.13.8 /uv /bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

FROM python:3.13-slim
RUN useradd --create-home --uid 1000 verbatim
WORKDIR /app
COPY --from=build /app/.venv .venv
COPY verbatim/ verbatim/
COPY scripts/ scripts/
COPY prompts/ prompts/
COPY migrations/ migrations/
COPY manifest.json ./
RUN mkdir -p data/raw/transcripts && chown -R verbatim data
USER verbatim
ENV PATH=/app/.venv/bin:$PATH PYTHONUNBUFFERED=1
# The scripts open prompts/, migrations/ and data/ relative to /app, so run them as modules from here:
#   docker run ... verbatim scripts.migrate
ENTRYPOINT ["python", "-m"]
CMD ["scripts.chat"]
