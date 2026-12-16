"""Tools the model can call: small, typed, read-only, bounded output."""

from __future__ import annotations

import json
import re
from collections.abc import Callable

from triage_agent.config import MAX_TOOL_OUTPUT, data_dir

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
    return json.dumps(sorted(p.stem for p in (data_dir() / "logs").glob("*.log")))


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
    path = data_dir() / "logs" / f"{service}.log"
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
    deploys = json.loads((data_dir() / "deploys.json").read_text())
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
    for d in json.loads((data_dir() / "deploys.json").read_text()):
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
