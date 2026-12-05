# Running the service

## Locally (Windows, from `product/`)
```bash
.venv/Scripts/python -m pip install -e ".[service]"
.venv/Scripts/volplatform-service serve            # http://127.0.0.1:8000
```
Open the page, click **Load demo data**, then **Fit surface**. API docs: `/api/docs`.

```bash
.venv/Scripts/volplatform-service schedule --once --underlyings ^SPX SPY   # one collect + fit
.venv/Scripts/volplatform-service verify-audit                            # exit 1 if tampered
```

## Docker
```bash
docker compose up -d --build
```
The API listens on 127.0.0.1:8000; the scheduler collects ^SPX and SPY daily at 21:30
(`TZ`, `VOLPLATFORM_SCHEDULE_AT`). Set `VOLPLATFORM_API_KEYS=desk:<16+ chars>` before
exposing it beyond this machine, and `VOLPLATFORM_ALLOW_NETWORK=0` for an air-gapped site.

## Calling the API
```bash
curl -X POST localhost:8000/api/v1/ops/price.bs -H "Content-Type: application/json" \
  -d '{"spot":100,"strike":100,"T":1,"r":0.05,"sigma":0.2,"option_type":"call"}'
```
Background operations (`surface.fit`, `calibrate.heston`, `data.collect`) answer `202`
with a job; poll `GET /api/v1/jobs/{id}`.
