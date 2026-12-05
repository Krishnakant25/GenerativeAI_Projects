# ADR-0007: Service layer: one operation table, audited, versioned, packaged (P11)

Status: accepted (2026-12-05)

## Decision
- **One operation table** (`service/operations.py`): 18 named operations, each a Pydantic
  input contract (bounded, unknown fields rejected) plus a handler. The HTTP API, the UI,
  the scheduler and the P12 copilot all go through `Platform.execute`, so nothing skips
  validation or the audit log. `GET /api/v1/operations` publishes the JSON schemas.
- **Background jobs** for fits, calibration and collection (thread pool, state in SQLite);
  a restart marks interrupted jobs failed instead of leaving them "running".
- **Audit log**: append-only, hash-chained (each record hashes the previous one), in the
  same SQLite file. `audit.verify` finds edited, reordered or removed records; truncating
  the newest records is only detectable if the head hash is kept elsewhere (stated, not
  solved).
- **Model registry**: immutable numbered versions per (kind, name) and an "active" pointer.
  Identical inputs (same fingerprint: code version, snapshot, parameters) return the stored
  version, which doubles as the cache. `models.promote` rolls back.
- **Auth**: `VOLPLATFORM_API_KEYS` (name:key, keys >= 16 chars, constant-time compare; the
  name is the audited actor). With no keys the service answers only Host = localhost,
  which also stops DNS rebinding from other browser tabs.
- **Air-gapped mode**: `VOLPLATFORM_ALLOW_NETWORK=0` refuses market-data fetching;
  `data.demo` stores a synthetic snapshot so the platform still works end to end.
- **UI**: one static HTML file, no CDN, no web fonts (works offline): vol smiles,
  book risk with a scenario heat map, pricing, model versions and the audit log.
- **Packaging**: 3-stage Dockerfile (maturin wheel, OCaml binary, slim Python runtime as a
  non-root user, read-only root, health check), compose file with the API bound to
  127.0.0.1 and a scheduler container. PyTorch is left out of the image; the surrogate
  calibration method answers 503 there.

## Verification
30 API contract tests through the HTTP layer (validation, auth, audit tamper detection,
40 concurrent writers, job failure and restart, version + rollback, network gating). The
UI was exercised in a browser (light, dark, 375 px). Docker could not run on the dev
machine, so a CI job builds the image and smoke-tests the running container.

## Bugs found while building it
- The SSVI surface extrapolated total variance outside the fitted maturities: ATM vol
  reached 491% as T -> 0, which the risk engine would have used. Vol is now flat outside.
- `executescript` commits implicitly, breaking the transaction wrapper on first start.
