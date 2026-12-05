"""Mini Incident Triage Agent.

Given an alert, the agent investigates local logs and deploy history with
read-only tools, then writes a short root-cause summary with evidence.

Usage:
    export ANTHROPIC_API_KEY=...
    python agent.py "ALERT: checkout-service 5xx rate > 5% since 14:03 UTC"
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
LOG_DIR = DATA_DIR / "logs"
MODEL = os.environ.get("TRIAGE_MODEL", "claude-sonnet-5-5")
MAX_STEPS = 8            # hard cap on agent loop iterations
MAX_TOOL_OUTPUT = 4000   # chars; keeps context bounded

SYSTEM_PROMPT = """You are an on-call incident triage assistant.
Investigate the alert using ONLY the tools provided. You are read-only: never
suggest you have changed anything.

Method:
1. Find which services show errors and when they started.
2. Trace errors upstream to the earliest failing component.
3. Check recent deploys around the start time and inspect suspicious diffs.

Finish with exactly this format:
ROOT CAUSE: <one sentence>
CONFIDENCE: <high|medium|low>
EVIDENCE:
- <log line or deploy fact>
SUGGESTED NEXT STEP: <one action for a human>

If the evidence is insufficient, say ROOT CAUSE: inconclusive."""

# --------------------------------------------------------------------------
# Tools: small, typed, read-only, bounded output
# --------------------------------------------------------------------------

def list_services() -> str:
    return json.dumps(sorted(p.stem for p in LOG_DIR.glob("*.log")))


def search_logs(service: str, pattern: str = "", level: str = "", limit: int = 20) -> str:
    path = LOG_DIR / f"{service}.log"
    if not path.is_file() or "/" in service or ".." in service:
        return f"error: unknown service '{service}'"
    try:
        rx = re.compile(pattern, re.IGNORECASE) if pattern else None
    except re.error as e:
        return f"error: invalid regex: {e}"
    lines = []
    for line in path.read_text().splitlines():
        if level and f" {level.upper()} " not in line:
            continue
        if rx and not rx.search(line):
            continue
        lines.append(line)
    lines = lines[: max(1, min(limit, 50))]
    return "\n".join(lines) or "(no matching lines)"


def list_recent_deploys(service: str = "") -> str:
    deploys = json.loads((DATA_DIR / "deploys.json").read_text())
    if service:
        deploys = [d for d in deploys if d["service"] == service]
    summary = [{k: d[k] for k in ("id", "service", "version", "time", "author", "message")}
               for d in deploys]
    return json.dumps(summary, indent=2)


def get_deploy_diff(deploy_id: str) -> str:
    for d in json.loads((DATA_DIR / "deploys.json").read_text()):
        if d["id"] == deploy_id:
            return d["diff"]
    return f"error: unknown deploy '{deploy_id}'"


TOOL_FUNCS = {
    "list_services": list_services,
    "search_logs": search_logs,
    "list_recent_deploys": list_recent_deploys,
    "get_deploy_diff": get_deploy_diff,
}

TOOLS = [
    {
        "name": "list_services",
        "description": "List services that have logs available.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "search_logs",
        "description": "Search one service's logs. Filter by regex pattern and/or level (INFO, WARN, ERROR).",
        "input_schema": {
            "type": "object",
            "properties": {
                "service": {"type": "string"},
                "pattern": {"type": "string", "description": "Case-insensitive regex"},
                "level": {"type": "string", "enum": ["INFO", "WARN", "ERROR"]},
                "limit": {"type": "integer", "description": "Max lines, 1-50"},
            },
            "required": ["service"],
        },
    },
    {
        "name": "list_recent_deploys",
        "description": "List recent deploys (id, service, version, time, author, message). Optionally filter by service.",
        "input_schema": {
            "type": "object",
            "properties": {"service": {"type": "string"}},
        },
    },
    {
        "name": "get_deploy_diff",
        "description": "Get the code/config diff for a deploy id.",
        "input_schema": {
            "type": "object",
            "properties": {"deploy_id": {"type": "string"}},
            "required": ["deploy_id"],
        },
    },
]


def run_tool(name: str, args: dict) -> tuple[str, bool]:
    """Returns (output, is_error). Never raises: errors go back to the model."""
    fn = TOOL_FUNCS.get(name)
    if fn is None:
        return f"error: unknown tool '{name}'", True
    try:
        out = fn(**args)
    except TypeError as e:
        return f"error: bad arguments: {e}", True
    return out[:MAX_TOOL_OUTPUT], out.startswith("error:")


# --------------------------------------------------------------------------
# Agent loop
# --------------------------------------------------------------------------

def triage(alert: str, client=None, verbose: bool = True) -> dict:
    if client is None:
        import anthropic
        client = anthropic.Anthropic()

    messages = [{"role": "user", "content": alert}]
    trace, usage = [], {"input_tokens": 0, "output_tokens": 0}
    started = time.time()

    for step in range(1, MAX_STEPS + 1):
        resp = client.messages.create(
            model=MODEL,
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=messages,
        )
        usage["input_tokens"] += resp.usage.input_tokens
        usage["output_tokens"] += resp.usage.output_tokens
        messages.append({"role": "assistant", "content": resp.content})

        if resp.stop_reason != "tool_use":
            report = "".join(b.text for b in resp.content if b.type == "text")
            return {"report": report, "steps": step, "trace": trace, "usage": usage,
                    "seconds": round(time.time() - started, 2)}

        results = []
        for block in resp.content:
            if block.type != "tool_use":
                continue
            output, is_error = run_tool(block.name, block.input)
            trace.append({"step": step, "tool": block.name, "input": block.input,
                          "output_preview": output[:200]})
            if verbose:
                print(f"  [step {step}] {block.name}({json.dumps(block.input)})", file=sys.stderr)
            results.append({"type": "tool_result", "tool_use_id": block.id,
                            "content": output, "is_error": is_error})
        messages.append({"role": "user", "content": results})

    return {"report": "ROOT CAUSE: inconclusive (step budget exhausted)", "steps": MAX_STEPS,
            "trace": trace, "usage": usage, "seconds": round(time.time() - started, 2)}


if __name__ == "__main__":
    alert = " ".join(sys.argv[1:]) or "ALERT: checkout-service 5xx rate > 5% since 14:03 UTC"
    print(f"Investigating: {alert}\n", file=sys.stderr)
    result = triage(alert)
    print(result["report"])
    print(f"\n-- {result['steps']} steps, {result['seconds']}s, "
          f"{result['usage']['input_tokens']} in / {result['usage']['output_tokens']} out tokens",
          file=sys.stderr)
