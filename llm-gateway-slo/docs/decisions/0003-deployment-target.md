# ADR-0003: Deploy to an Oracle Cloud Always-Free VM, containerized

- **Status:** accepted
- **Date:** 2026-07-17

## Context

Phase 6 (PLAN.md) exists to produce *measured* operational evidence: 30+ days of published
uptime history, real incidents, real postmortems. That goal constrains the hosting choice more
than cost or convenience does — the deployment target is not just where the code runs, it is the
instrument that produces the numbers on the status page.

This resolves **DECISIONS.md D6**.

Two properties matter:

1. **Always-on.** The SLO is availability over a 30-day window (`slo.window_days`). A host that
   sleeps injects downtime that is an artifact of the host, not of the gateway, and makes the
   published number meaningless — it measures the free tier, not the system.
2. **Durable local state.** Trace and budget history live in SQLite (D2). Uptime history that
   resets on redeploy is not history.

## Decision

**Oracle Cloud Always-Free ARM (Ampere A1) VM, running the gateway and Ollama under Docker
Compose**, with provider secrets injected from a `.env` file on the host.

Ollama runs as a compose service rather than on the host, so the entire fallback chain declared
in `config/gateway.yaml` — including its local last resort — comes up reproducibly on any target.

The image bakes in the all-MiniLM-L6-v2 weights rather than fetching them at startup.

## Consequences

- **The uptime number means something.** An always-on VM makes downtime attributable to the
  gateway or its providers, which is the entire point of the phase.
- **A real ops story.** systemd, disk pressure, log rotation, and kernel updates all become
  things that can page us. That is a cost during Phase 6 and the product of Phase 6 — the
  postmortems in `docs/postmortems/` can only come from a host that can actually break.
- **State survives redeploys** via the `gateway-data` named volume. This makes the volume the
  single most important thing to back up; losing it erases the SLO history.
- **Cold starts are self-contained.** With weights in the image and `HF_HUB_OFFLINE=1`, a restart
  during an incident cannot be blocked by HuggingFace being down.
- **We accept a large image** (~2.5GB, torch-dominated). Mitigated by the CPU-only wheel index,
  but not eliminated. The alternative was worse — see below.
- **We accept slower local inference.** Ampere A1 is CPU-only, so the Ollama fallback is
  measured in seconds, not milliseconds. This is honest: the fallback exists to keep the gateway
  answering when every hosted provider is down, and a slow answer beats a 503. The load test
  (`docs/loadtest.md`) must report cached, hosted-provider, and local-fallback latencies
  separately rather than blending them into one misleading p95.
- **Oracle reclaims idle Always-Free instances.** Monitoring must therefore watch the host, not
  only the app — an unmonitored reclaim would look like a gateway outage.

## Alternatives considered

- **Own PC + Cloudflare Tunnel (D6b).** $0 and full control, but uptime becomes a function of
  whether a desktop is powered on. Every published availability number would carry an asterisk,
  which defeats the purpose of publishing one.
- **Railway / Render free tier (D6c).** By far the easiest path, and rejected precisely because
  of that ease: the sleep behavior and request limits distort exactly the metric the project is
  built to measure. Cold-start latency would dominate p95 and would be the host's number, not
  ours.
- **Shipping the `hashing` embedder to keep the image small.** Tempting (~200MB image, no torch),
  but `docs/cache-eval.md` chose the 0.90 similarity threshold from a labeled eval run *with
  MiniLM*. The hashing embedder is a bag-of-tokens vectorizer with no semantic behavior, so that
  threshold would carry no meaning and the published cache hit-rate would be measuring a
  different system than the one documented. Image size is a build-time cost; an invalid eval is
  a credibility cost.
- **Downloading model weights at container start.** Smaller image, but it adds a third-party
  network dependency to the restart path — the one path that matters most during an incident.
