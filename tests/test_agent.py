"""Agent loop tests with a scripted fake model (no API key needed)."""

import json
from types import SimpleNamespace as NS

from triage_agent.agent import triage
from triage_agent.config import MAX_STEPS


def _resp(content=None, tool_calls=None):
    """Builds an object shaped like an OpenAI ChatCompletion."""
    msg = NS(content=content, tool_calls=tool_calls)
    return NS(choices=[NS(message=msg)],
              usage=NS(prompt_tokens=100, completion_tokens=20))


def _call(i, name, args):
    return NS(id=i, type="function", function=NS(name=name, arguments=json.dumps(args)))


class FakeClient:
    """Replays a fixed sequence of model responses."""
    def __init__(self, script):
        self.script, self.calls = list(script), []
        self.chat = NS(completions=self)

    def create(self, **kwargs):
        self.calls.append({**kwargs, "messages": list(kwargs["messages"])})  # snapshot
        return self.script.pop(0)


def test_loop_runs_tools_and_returns_report():
    script = [
        _resp(tool_calls=[_call("t1", "search_logs", {"service": "payments", "level": "ERROR"})]),
        _resp(tool_calls=[_call("t2", "get_deploy_diff", {"deploy_id": "dep-302"})]),
        _resp(content="ROOT CAUSE: dep-302 cut pool_size 20->2"),
    ]
    client = FakeClient(script)
    result = triage("alert", client=client, verbose=False)

    assert "dep-302" in result["report"]
    assert result["steps"] == 3
    assert [t["tool"] for t in result["trace"]] == ["search_logs", "get_deploy_diff"]
    # the diff was actually fed back to the model
    last_msg = client.calls[2]["messages"][-1]
    assert last_msg["role"] == "tool" and last_msg["tool_call_id"] == "t2"
    assert "pool_size: 2" in last_msg["content"]


def test_invalid_json_arguments_returned_as_error():
    bad = NS(id="t1", type="function", function=NS(name="list_services", arguments="{oops"))
    client = FakeClient([_resp(tool_calls=[bad]), _resp(content="ROOT CAUSE: inconclusive")])
    triage("alert", client=client, verbose=False)
    assert client.calls[1]["messages"][-1]["content"].startswith("error:")


def test_step_budget_enforced():
    loop = [_resp(tool_calls=[_call(f"t{i}", "list_services", {})])
            for i in range(MAX_STEPS)]
    result = triage("alert", client=FakeClient(loop), verbose=False)
    assert "inconclusive" in result["report"]
