# Running the engine with Docker Compose

This packages the two web services — the **FastAPI** API and the **Streamlit**
dashboard — into containers. It does **not** containerise Ollama.

## The one caveat that shapes everything: Ollama runs on the HOST

The local LLM (Layer 2) is **not** a container. `ollama serve` runs on your host
machine and the API container reaches it over the network at
`http://host.docker.internal:11434`.

This is a deliberate, honest design choice, not a shortcut:

- **GPU passthrough into containers is fragile on Windows/WSL2.** Getting the
  model to use the GPU from inside a Linux container on Docker Desktop is exactly
  the kind of environment-specific friction that adds no analytical value.
- **The model image would be multi-GB.** Baking `llama3.1:8b` into an image bloats
  it for zero benefit when a perfectly good Ollama server already runs on the host.
- **It keeps the containers small and the boundary clean.** The containers hold
  only Python + this app; the model stays where it already lives.

So: **start Ollama on the host first**, then bring up the containers.

If you have no Ollama at all, run in read-only demo mode instead — set
`DEMO_MODE=true` on the `api` service in `docker-compose.yml`. The API then serves
the committed `db/causal_engine.db` snapshot and refuses the pipeline/LLM
endpoints (same behaviour as the hosted Render demo).

## Prerequisites

- Docker Desktop (WSL2 backend on Windows) — `docker info` must succeed.
- Ollama running on the host with the model pulled, **unless** using demo mode:
  ```
  ollama serve
  ollama pull llama3.1:8b-instruct-q4_0
  ```

## Commands

```bash
# From this directory (Cross-Asset Causal Discovery Engine/):

docker compose build          # build the shared image (api + dashboard)
docker compose up             # start both services (add -d to detach)
docker compose ps             # show health status of both containers
docker compose logs -f api    # follow API logs
docker compose down           # stop and remove the containers
```

Once up:

- API + interactive docs: <http://localhost:8000/docs>
- Dashboard: <http://localhost:8501>

## What runs where

| Service | Image | Port | Reaches |
|---|---|---|---|
| `api` | `causal-engine:latest` (uvicorn) | 8000 | Ollama on host via `host.docker.internal:11434` |
| `dashboard` | same image (streamlit) | 8501 | `api` service at `http://api:8000` |
| **Ollama** | **not containerised — host** | 11434 | — |

Both containers share one image (identical code + dependencies); Compose just
overrides the command per service, so the build runs once.

## Health checks

- `api`: `curl -fsS http://localhost:8000/health` (the API's own health endpoint).
- `dashboard`: `curl -fsS http://localhost:8501/_stcore/health` (Streamlit's
  built-in health endpoint).

`dashboard` waits for `api` to report healthy (`depends_on: service_healthy`)
before it starts. `docker compose ps` shows the live status of both.

## Data persistence

`./db` is bind-mounted into the `api` container, so:

- the committed `causal_engine.db` snapshot is available on first start, and
- any new runs written by the pipeline persist across container restarts.

## Env vars (set in `docker-compose.yml`)

| Var | Service | Purpose |
|---|---|---|
| `OLLAMA_HOST` | api | Points the LLM client at host Ollama (`http://host.docker.internal:11434`). |
| `CAUSAL_ENGINE_DB` | api | DB path inside the container (`db/causal_engine.db`). |
| `DEMO_MODE` | api | `true` → read-only snapshot server, no host Ollama needed. |
| `API_BASE_URL` | dashboard | Where the dashboard finds the API (`http://api:8000`). |

## Linux note

`host.docker.internal` resolves natively on Docker Desktop (Windows/macOS). On
native Linux it needs the `extra_hosts: ["host.docker.internal:host-gateway"]`
entry already present in `docker-compose.yml`.
