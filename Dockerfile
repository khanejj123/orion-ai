# CPU image for development, tests and smoke runs.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install -e ".[dev]"

COPY configs ./configs
COPY tests ./tests
COPY benchmarks ./benchmarks

CMD ["pytest", "-q"]
