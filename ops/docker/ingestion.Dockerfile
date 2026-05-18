# robotfleet-rl-infra Cloud Ingestion Service
# Subscribes to NATS, validates and indexes episodes — no GPU needed
FROM python:3.10-slim

WORKDIR /app

# Install system deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl \
    && rm -rf /var/lib/apt/lists/*

# Install core ingestion deps only (lighter than full requirements.txt)
COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir nats-py pyyaml pydantic tqdm && \
    pip install --no-cache-dir -r requirements.txt

# Install package in editable mode
COPY . .
RUN pip install --no-cache-dir -e .

ENV PYTHONUNBUFFERED=1
CMD ["python", "-m", "cloud.ingestion"]
