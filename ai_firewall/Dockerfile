# ── Stage 1: builder ─────────────────────────────────────────────────────────
FROM python:3.12-slim AS builder

WORKDIR /build

# System deps needed to compile some wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ curl \
    && rm -rf /var/lib/apt/lists/*

# Copy everything hatchling needs to build the package:
# pyproject.toml declares the build, README.md is referenced by it,
# and ai_firewall/ is the actual package source.
COPY pyproject.toml .
COPY README.md .
COPY ai_firewall/ ./ai_firewall/

# Install into an isolated venv.
# Use a regular install (no -e flag) — editable installs are for local
# development and break inside containers where the source path changes.
RUN python -m venv /venv && \
    /venv/bin/pip install --upgrade pip --no-cache-dir && \
    /venv/bin/pip install ".[eval]" --no-cache-dir


# ── Stage 2: runtime ─────────────────────────────────────────────────────────
FROM python:3.12-slim AS runtime

WORKDIR /app

# Carry over only the built venv — no compilers or build tools in the final image
COPY --from=builder /venv /venv

# Copy project source into the runtime image
COPY ai_firewall/ ./ai_firewall/
COPY eval/         ./eval/
COPY tests/        ./tests/
COPY run_tests.py  .

# Make the venv the default Python
ENV PATH="/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OLLAMA_BASE_URL="http://localhost:11434"

# Non-root user — good security practice
RUN useradd -m appuser && chown -R appuser /app
USER appuser

# Health-check: verify the package imports cleanly
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "from ai_firewall import FirewallConfig; print('ok')" || exit 1

# Default: run unit tests.
# Override in docker-compose or `docker run` with a different command.
CMD ["python", "run_tests.py", "-v"]