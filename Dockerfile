# Slim, single-stage image for the triage API.
#
# It installs the package (which pulls FastAPI, uvicorn and the rest), then runs as a
# non-root user with a writable /data directory for the SQLite database. uvicorn binds to
# 0.0.0.0 so the port is reachable from outside the container; the host decides what to
# expose via its port mapping.
FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Copy only what the build needs (pyproject reads README.md), so the layer caches well.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install .

# Run as an unprivileged user; give it an owned /data so a fresh named volume inherits
# write permission on first mount.
RUN useradd --create-home --uid 1000 app \
    && mkdir -p /data \
    && chown -R app:app /data
USER app

ENV TRIAGE_DATABASE_PATH=/data/triage.db
EXPOSE 8000

CMD ["uvicorn", "triage.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
