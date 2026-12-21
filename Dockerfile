# syntax=docker/dockerfile:1
# Demo/CI container for a stdlib-only library. No server, no port.
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src
RUN useradd --create-home --uid 10001 appuser
WORKDIR /app
COPY src ./src
COPY examples ./examples
COPY scripts/health_check.py ./scripts/health_check.py
USER appuser
HEALTHCHECK --interval=60s --timeout=30s --retries=3 \
  CMD python scripts/health_check.py
CMD ["python", "examples/demo.py"]
