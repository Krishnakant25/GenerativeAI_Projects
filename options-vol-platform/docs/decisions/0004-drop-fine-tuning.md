# ADR-0004: Drop P13 (SFT + DPO fine-tuned copilot)

Status: accepted (2026-11-29, Krishna)

## Context
P13 planned SFT then DPO of a small Qwen model on Colab, so the risk copilot would call tools
and refuse or clarify rather than invent numbers. Krishna's resume already shows SFT and DPO
(Vaia; financial LLM fine-tuning project), so P13 adds the least new evidence of any phase,
and it is the only phase that cannot run on this machine.

## Decision
Drop P13. The P12 copilot runs on the stock local model (qwen2.5:7b via Ollama). Its
refuse-or-clarify behaviour comes from the design instead: the LLM never computes numbers,
only the engine does, and the evaluation set measures tool-call accuracy, numeric
faithfulness and refusal rate.

## Consequences
Engagement stage E5 no longer includes a fine-tuned model swap. The P12 baseline is the result.
