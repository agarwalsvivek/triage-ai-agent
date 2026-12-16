"""Mini Incident Triage Agent.

Given an alert, the agent investigates local logs and deploy history with
read-only tools, then writes a short root-cause summary with evidence.

Usage:
    export OPENAI_API_KEY=...
    python agent.py "ALERT: checkout-service 5xx rate > 5% since 14:03 UTC"
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from collections.abc import Callable
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
LOG_DIR = DATA_DIR / "logs"
DEFAULT_MODEL = "gpt-5.4-mini"  # override with TRIAGE_MODEL (read at call time, after .env loads)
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

# name -> (function, JSON schema). Filled in by @tool, so each tool's schema
# sits next to its code and its name is written once: the function name.
TOOLS: dict[str, tuple[Callable[..., str], dict]] = {}


def tool(description: str, properties: dict | None = None, required: list[str] | None = None):
    """Registers the decorated function as a tool the model can call."""
    def register(fn: Callable[..., str]) -> Callable[..., str]:
        parameters = {"type": "object", "properties": properties or {}}
        if required:
            parameters["required"] = required
        TOOLS[fn.__name__] = (fn, {"name": fn.__name__, "description": description,
                                   "parameters": parameters})
        return fn
    return register


@tool("List services that have logs available.")
def list_services() -> str:
    return json.dumps(sorted(p.stem for p in LOG_DIR.glob("*.log")))


@tool(
    "Search one service's logs. Filter by regex pattern and/or level (INFO, WARN, ERROR).",
    properties={
        "service": {"type": "string"},
        "pattern": {"type": "string", "description": "Case-insensitive regex"},
        "level": {"type": "string", "enum": ["INFO", "WARN", "ERROR"]},
        "limit": {"type": "integer", "description": "Max lines, 1-50"},
    },
    required=["service"],
)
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


@tool(
    "List recent deploys (id, service, version, time, author, message). Optionally filter by service.",
    properties={"service": {"type": "string"}},
)
def list_recent_deploys(service: str = "") -> str:
    deploys = json.loads((DATA_DIR / "deploys.json").read_text())
    if service:
        deploys = [d for d in deploys if d["service"] == service]
    summary = [{k: d[k] for k in ("id", "service", "version", "time", "author", "message")}
               for d in deploys]
    return json.dumps(summary, indent=2)


@tool(
    "Get the code/config diff for a deploy id.",
    properties={"deploy_id": {"type": "string"}},
    required=["deploy_id"],
)
def get_deploy_diff(deploy_id: str) -> str:
    for d in json.loads((DATA_DIR / "deploys.json").read_text()):
        if d["id"] == deploy_id:
            return d["diff"]
    return f"error: unknown deploy '{deploy_id}'"


# OpenAI wraps each function definition in {"type": "function", "function": {...}}
OPENAI_TOOLS = [{"type": "function", "function": schema} for _, schema in TOOLS.values()]


def run_tool(name: str, args: dict) -> tuple[str, bool]:
    """Returns (output, is_error). Never raises: errors go back to the model."""
    entry = TOOLS.get(name)
    if entry is None:
        return f"error: unknown tool '{name}'", True
    fn, _ = entry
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
        import openai
        client = openai.OpenAI()
    model = os.environ.get("TRIAGE_MODEL", DEFAULT_MODEL)

    messages =[{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": alert}]
    trace, usage = [], {"input_tokens": 0, "output_tokens": 0}
    started = time.time()

    for step in range(1, MAX_STEPS + 1):
        resp = client.chat.completions.create(
            model=model,
            max_completion_tokens=4096,  # reasoning models spend part of this thinking
            tools=OPENAI_TOOLS,
            messages=messages,
        )
        usage["input_tokens"] += resp.usage.prompt_tokens
        usage["output_tokens"] += resp.usage.completion_tokens
        msg = resp.choices[0].message
        tool_calls = msg.tool_calls or []
        assistant_msg = {"role": "assistant", "content": msg.content}
        if tool_calls:
            assistant_msg["tool_calls"] = [
                {"id": c.id, "type": "function",
                 "function": {"name": c.function.name, "arguments": c.function.arguments}}
                for c in tool_calls]
        messages.append(assistant_msg)

        if not tool_calls:
            return {"report": msg.content or "", "steps": step, "trace": trace, "usage": usage,
                    "seconds": round(time.time() - started, 2)}

        # OpenAI wants one {"role": "tool"} message per call, not a combined list
        for call in tool_calls:
            name = call.function.name
            try:
                args = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError as e:
                args, output = {}, f"error: arguments are not valid JSON: {e}"
            else:
                output, _ = run_tool(name, args)
            trace.append({"step": step, "tool": name, "input": args,
                          "output_preview": output[:200]})
            if verbose:
                print(f"  [step {step}] {name}({json.dumps(args)})", file=sys.stderr)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": output})

    return {"report": "ROOT CAUSE: inconclusive (step budget exhausted)", "steps": MAX_STEPS,
            "trace": trace, "usage": usage, "seconds": round(time.time() - started, 2)}


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent / ".env")  # real env vars take precedence

    alert =" ".join(sys.argv[1:]) or "ALERT: checkout-service 5xx rate > 5% since 14:03 UTC"
    print(f"Investigating: {alert}\n", file=sys.stderr)
    result = triage(alert)
    print(result["report"])
    print(f"\n-- {result['steps']} steps, {result['seconds']}s, "
          f"{result['usage']['input_tokens']} in / {result['usage']['output_tokens']} out tokens",
          file=sys.stderr)
