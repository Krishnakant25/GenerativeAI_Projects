# Single image shared by both services (api + dashboard). They run the SAME
# codebase and dependency set, so one build serves both; docker-compose just
# overrides the command per service. Ollama is NOT built here — it runs on the
# host and is reached over the network (see DOCKER.md).
FROM python:3.11-slim

# curl is used by the compose health checks; build tools are occasionally needed
# by scientific wheels that lack a manylinux build for this platform.
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install deps first for layer caching (only re-runs when requirements change).
COPY requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Application code (the .dockerignore keeps venv/results/caches out of context).
COPY . .

# Documented default; docker-compose overrides per service.
EXPOSE 8000 8501
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
