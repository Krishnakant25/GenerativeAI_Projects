# Gateway image. Two stages so torch's build-time bulk never reaches the runtime layer.
#
# The image bakes in the all-MiniLM-L6-v2 weights (see the builder stage). That is deliberate:
# the cache threshold in docs/cache-eval.md was measured with MiniLM, so shipping the hashing
# embedder instead would silently invalidate the published numbers. Baking it also means a cold
# start needs no network round-trip to HuggingFace — a restart during an incident should not
# depend on a third party being up.

FROM python:3.11-slim AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    SENTENCE_TRANSFORMERS_HOME=/opt/models

WORKDIR /build
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# README.md is required here only because pyproject's `readme` field points at it.
COPY pyproject.toml README.md ./
COPY src ./src

# The CPU wheel index keeps x86 builds from dragging in ~2GB of nvidia-* CUDA deps that a
# CPU-only VM would never use. It is an *extra* index so aarch64 (the Oracle Ampere target)
# still resolves torch from PyPI, which publishes CPU-only ARM wheels anyway.
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu ".[embeddings]"

# Warm the model into /opt/models at build time rather than on first request.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"


FROM python:3.11-slim

# Non-root: the gateway holds provider API keys and needs no privileges beyond binding 8000.
RUN useradd --create-home --uid 10001 gateway

COPY --from=builder /opt/venv /opt/venv
COPY --from=builder --chown=gateway:gateway /opt/models /opt/models

WORKDIR /app

# Config and postmortems are read at runtime from paths relative to WORKDIR. Both are also
# bind-mounted in docker-compose.yml so they can change without a rebuild; baking them in
# keeps `docker run` on the bare image working.
COPY --chown=gateway:gateway config ./config
COPY --chown=gateway:gateway docs/postmortems ./docs/postmortems

# Trace + budget SQLite live here. Mounted as a named volume in compose so they survive
# redeploys — losing them would erase the uptime history the SLO story is built on.
RUN mkdir -p /app/data && chown gateway:gateway /app/data

ENV PATH="/opt/venv/bin:$PATH" \
    SENTENCE_TRANSFORMERS_HOME=/opt/models \
    HF_HUB_OFFLINE=1 \
    PYTHONUNBUFFERED=1 \
    GATEWAY_CONFIG_PATH=config/gateway.yaml \
    GATEWAY_TRACE_DB=data/traces.db \
    GATEWAY_BUDGET_DB=data/budget.db \
    GATEWAY_POSTMORTEMS_DIR=docs/postmortems

USER gateway
EXPOSE 8000
VOLUME ["/app/data"]

# python -c rather than curl: the slim base has no curl, and adding one for a healthcheck
# is a package's worth of attack surface for a one-line HTTP GET.
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import sys,urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

CMD ["uvicorn", "gateway.main:app", "--host", "0.0.0.0", "--port", "8000"]
