# Postmortem: <title>

- **Date:** YYYY-MM-DD
- **Duration:** <start> → <end> (<total>)
- **Impact:** what requests were affected, and how badly (numbers). For the router this is
  usually *misroutes*: requests sent to a tier that could not answer them adequately.
- **Severity:** SEV1 | SEV2 | SEV3

Blameless. We describe systems and decisions, not people.

## Summary

Two or three sentences: what broke, blast radius, how it was resolved.

## Timeline (local time)

- `HH:MM` — first signal / alert.
- `HH:MM` — investigation started.
- `HH:MM` — root cause identified.
- `HH:MM` — mitigation applied (policy rollback? tier pinned?).
- `HH:MM` — resolved.

## Root cause

The actual mechanism. Go past "the classifier was wrong" to *why the policy let a
low-confidence call through without escalating*.

## What went well / what went poorly

## Action items

| Action | Owner | Status |
|---|---|---|
| ... | ... | todo |
