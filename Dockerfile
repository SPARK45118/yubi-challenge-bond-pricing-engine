FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY pyproject.toml README.md SUBMISSION.md ./
COPY src/ ./src/
COPY tests/ ./tests/
COPY examples/ ./examples/

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir ".[dev]"

CMD ["python", "-m", "pytest", "-v"]
