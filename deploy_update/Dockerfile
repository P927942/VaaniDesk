FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    VAANIDESK_ROOT=/app

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --upgrade pip && pip install .

COPY configs ./configs
COPY data ./data
COPY scripts ./scripts

RUN useradd --create-home --uid 1000 vaani && mkdir -p /app/runs && chown -R vaani /app
USER vaani

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import os, urllib.request; urllib.request.urlopen('http://localhost:%s/health' % os.environ.get('PORT', '8000'))" || exit 1

# Single worker per container: calls are long-lived WebSockets handled by asyncio.
# Scale horizontally (more containers behind a load balancer) rather than with workers.
CMD ["sh", "-c", "uvicorn vaanidesk.main:app --host 0.0.0.0 --port ${PORT:-8000} --ws-ping-interval 20 --proxy-headers --forwarded-allow-ips='*'"]
