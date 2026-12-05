"""Offline tests: tools + agent loop with a scripted fake model (no API key needed).

Run: python -m pytest -q   (or: python test_agent.py)
"""

import json
from types import SimpleNamespace as NS

import agent


# ---- tool tests ----------------------------------------------------------

def test_list_services():
    assert agent.list_services() == '["checkout", "inventory", "payments"]'


def test_search_logs_filters_level_and_pattern():
    out = agent.search_logs("payments", pattern="pool", level="ERROR")
    assert out.count("\n") == 3 and "exhausted" in out


def test_search_logs_rejects_path_traversal():
    assert agent.search_logs("../deploys").startswith("error:")


def test_bad_args_returned_as_error_not_raised():
    out, is_err = agent.run_tool("get_deploy_diff", {"wrong": 1})
    assert is_err and "bad arguments" in out


# ---- agent loop test with a fake client ----------------------------------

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
    result = agent.triage("alert", client=client, verbose=False)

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
    agent.triage("alert", client=client, verbose=False)
    assert client.calls[1]["messages"][-1]["content"].startswith("error:")


def test_step_budget_enforced():
    loop = [_resp(tool_calls=[_call(f"t{i}", "list_services", {})])
            for i in range(agent.MAX_STEPS)]
    result = agent.triage("alert", client=FakeClient(loop), verbose=False)
    assert "inconclusive" in result["report"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
