# ReRead — an IoT fault-triage agent, traced with Sentry

ReRead triages STM32/IoT device fault logs into six categories (power,
sensor drift, network, motor, thermal, unknown sensor). Its model is a
small Naive Bayes classifier that runs locally — no external LLM, no API
key — so every number here is reproducible offline. Token counts are the
real whitespace-token counts of the context handed to the model and of
its reply.

The interesting part is not the classifier. It is what Sentry Agent
Tracing showed about the first version of the agent loop:

- **v1** re-read the *entire* service manual for every single log line,
  made one model call per line, and retried a doomed `escalate` tool
  five times on unknown-sensor cases.
- **v2** deduplicates log lines, retrieves only the relevant manual
  section, makes one model call per case, and replaces the retry loop
  with one attempt plus a fallback report.

## Run it

```bash
pip install sentry-sdk
python agent.py --version both          # local span summary + runs/*.json
SENTRY_DSN="https://...@...ingest.sentry.io/..." python agent.py --version both
python -m unittest -v
```

With `SENTRY_DSN` set, spans go to Sentry (`traces_sample_rate=1.0`,
environment = `v1`/`v2` so the two versions compare side by side in
Dashboards → AI Agents). Without it, the same spans are summarised
locally and written to `runs/v1.json` / `runs/v2.json`.

## Instrumentation

Manual `gen_ai.*` spans (there is no framework integration to plug in):

| Span | Op | Key attributes |
|---|---|---|
| `invoke_agent ReRead Fault Triage` | `gen_ai.invoke_agent` | agent name, conversation id, run totals, predicted/correct |
| `chat naive-bayes-local-v1` | `gen_ai.chat` | request/response model, input/output messages, `gen_ai.usage.input_tokens` / `output_tokens` |
| `execute_tool <name>` | `gen_ai.execute_tool` | tool name, arguments, result, `error.type` + error status on failure |

Every span in a case carries the same `gen_ai.conversation.id`
(`reread-v1-case-01`, `reread-v2-case-01`, …).

## Results (12 cases, same input both versions)

See `runs/v1.json` and `runs/v2.json` for the full per-case record.

MIT licensed. Built December 2026 for the Sentry Agent Tracing Challenge.
