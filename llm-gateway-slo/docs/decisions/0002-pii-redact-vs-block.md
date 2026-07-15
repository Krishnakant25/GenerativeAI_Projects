# ADR-0002: PII policy — redact (reversible) by default, block as opt-in

- **Status:** accepted
- **Date:** 2026-07-15

## Context

The gateway detects PII in a prompt before it leaves for an external provider (ARCHITECTURE.md
step ③). Once detected, there are two possible responses:

1. **Redact** — replace each PII span with a placeholder (`<PII_EMAIL_1>`), send the masked
   prompt, and restore the real values in the response. The request still succeeds; the provider
   never sees the raw value.
2. **Block** — reject the request outright when PII is present.

The detector is a regex pack with measured, imperfect recall (`docs/pii-eval.md`: ~86% on the eval
set, with named entities entirely out of scope). This imperfection shapes the decision: whatever
we choose must degrade sensibly when detection is wrong.

## Decision

**Default to `redact`; offer `block` as a per-key opt-in** (`keys[].pii.mode`).

## Consequences

- **Redact keeps the gateway useful** for the common, legitimate case — a user who happens to
  include an email or phone in an otherwise-normal prompt still gets an answer, with their PII
  never egressed and transparently restored.
- **Reversible masking is deterministic**, so two prompts differing only in PII values redact
  identically — which is what lets the semantic cache stay PII-agnostic while each caller still
  gets *their own* values restored.
- **`block` exists for stricter tenants** (compliance, shared keys) who prefer a hard failure over
  any chance of imperfect masking. It is opt-in because a false-positive detection (see the ISBN
  over-redaction in the eval) would otherwise reject a legitimate request.
- **Neither mode is a guarantee.** With <100% recall, redact can still leak an undetected span and
  block can still admit one. We publish the recall rather than imply safety, and treat NER (names)
  as the documented next detection layer (DECISIONS.md D4).

## Alternatives considered

- **Block by default.** Safer-sounding, but with imperfect detection it produces frequent
  false-reject frustration (the ISBN case would 400 a normal request), and it doesn't actually
  close the leak path for *undetected* PII — it only punishes the detected, benign case.
- **Redact only, no block option.** Simpler, but denies strict tenants the stronger posture they
  may be required to take.
- **Silent drop of PII (mask without restore).** Rejected — it corrupts responses that
  legitimately need the value echoed and is surprising to the caller.
