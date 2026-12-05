# volplatform service image. Build from options-vol-platform/product:
#     docker build -t volplatform .
# Three stages: Rust core -> wheel, OCaml payoff binary, then a slim runtime that never
# contains a compiler. The neural surrogate (PyTorch) is left out to keep the image small;
# calibrate.heston with method "surrogate" answers 503 here and "classical" works.

FROM ghcr.io/pyo3/maturin:v1.7.4 AS rust
WORKDIR /build
COPY rust/volcore ./rust/volcore
RUN maturin build --release -i python3.11 -m rust/volcore/Cargo.toml -o /wheels

FROM ocaml/opam:debian-12-ocaml-5.3 AS ocaml
WORKDIR /home/opam/payoff
RUN opam install -y dune yojson
COPY --chown=opam:opam ocaml/dune-project ocaml/volpayoff.opam ./
COPY --chown=opam:opam ocaml/lib ./lib
COPY --chown=opam:opam ocaml/bin ./bin
RUN opam exec -- dune build bin/main.exe && cp _build/default/bin/main.exe /home/opam/volpayoff

FROM python:3.11-slim-bookworm AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    VOLPLATFORM_DATA_DIR=/data VOLPLATFORM_STATE_DIR=/data/service \
    VOLPLATFORM_MODEL_DIR=/models VOLPLATFORM_PAYOFF_BIN=/usr/local/bin/volpayoff
COPY --from=rust /wheels /tmp/wheels
COPY --from=ocaml /home/opam/volpayoff /usr/local/bin/volpayoff
COPY pyproject.toml README.md /src/
COPY src /src/src
# tzdata: the scheduler's TZ setting needs it, or "21:30" silently means 21:30 UTC.
RUN apt-get update && apt-get install -y --no-install-recommends tzdata \
    && rm -rf /var/lib/apt/lists/* \
    && pip install /tmp/wheels/*.whl "/src[service]" && rm -rf /tmp/wheels /src \
    && useradd --create-home --uid 10001 vol && mkdir -p /data /models \
    && chown vol:vol /data /models
USER vol
VOLUME ["/data"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)"
CMD ["volplatform-service", "serve", "--host", "0.0.0.0", "--port", "8000"]
