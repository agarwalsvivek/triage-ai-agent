# Mini Incident Triage Agent

An LLM agent that investigates a production alert the way an on-call engineer
would (logs → upstream dependency → recent deploys → diff) and writes a
root-cause summary with evidence. Read-only by design.

## Run

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync                               # creates .venv and installs deps from uv.lock
echo 'OPENAI_API_KEY=sk-...' > .env   # or export it in your shell
uv run triage "ALERT: checkout-service 5xx rate > 5% since 14:03 UTC"
uv run pytest -q                      # offline tests, no API key needed
```

## Configuration

Settings come from environment variables. The `triage` command also reads them
from a `.env` file in the project root; variables already set in your shell
take precedence.

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | none (required) | API key for the OpenAI client |
| `TRIAGE_MODEL` | `gpt-5.4-mini` | Model the agent uses |
| `TRIAGE_DATA_DIR` | `data/` in the project | Folder with the incident to investigate: `logs/*.log` and `deploys.json` |

The step budget (`MAX_STEPS`) and the tool output cap (`MAX_TOOL_OUTPUT`) are
constants in [`src/triage_agent/config.py`](src/triage_agent/config.py).

## The planted incident

`data/` contains a fake 3-service system. At 14:02 UTC deploy `dep-302`
changes `payments` DB `pool_size` from 20 to 2. Checkout starts returning 502s
a minute later. A red herring (inventory cache warning) is included. The
agent should identify `dep-302` as the root cause.

## Design decisions

- **Hand-written tool loop** (~40 lines) instead of a framework, so every step is visible.
- **Narrow, read-only tools** with bounded output; tool errors are returned to the model, never raised.
- **Hard step budget** (`MAX_STEPS`); the agent reports "inconclusive" rather than guessing.
- **Trace + token usage** returned with every run.
- **Deterministic tests** using a scripted fake client.

## Next steps

- Add more scenarios to `data/` and an eval script that scores accuracy, steps, and cost.
- Swap file-based tools for real ones (Loki/Elasticsearch, Prometheus, GitHub API).
- Post the report to Slack.
