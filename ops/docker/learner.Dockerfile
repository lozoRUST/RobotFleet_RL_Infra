# robotfleet-rl-infra Learner Service
# Requires GPU (CUDA 12.1) for PyTorch training
FROM pytorch/pytorch:2.6.0-cuda12.1-cudnn9-runtime

WORKDIR /app

# Install system deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps first (layer caching)
COPY requirements.txt requirements-dev.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.txt

# Install package in editable mode
COPY . .
RUN pip install --no-cache-dir -e .

ENV PYTHONUNBUFFERED=1
CMD ["python", "-m", "learner"]
