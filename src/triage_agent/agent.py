"""The agent loop: ask the model, run the tools it requests, repeat until it
answers or the step budget runs out."""

from __future__ import annotations

import json
import sys
import time

from triage_agent.config import MAX_STEPS, model_name
from triage_agent.prompts import SYSTEM_PROMPT
from triage_agent.tools import OPENAI_TOOLS, run_tool


def triage(alert: str, client=None, verbose: bool = True) -> dict:
    if client is None:
        import openai
        client = openai.OpenAI()
    model = model_name()

    messages = [{"role": "system", "content": SYSTEM_PROMPT},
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
