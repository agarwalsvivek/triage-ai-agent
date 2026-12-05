"""Offline tests: tools + agent loop with a scripted fake model (no API key needed).

Run: python -m pytest -q   (or: python test_agent.py)
"""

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

def _resp(stop, *blocks):
    return NS(stop_reason=stop, content=list(blocks),
              usage=NS(input_tokens=100, output_tokens=20))


class FakeClient:
    """Replays a fixed sequence of model responses."""
    def __init__(self, script):
        self.script, self.calls = list(script), []
        self.messages = self

    def create(self, **kwargs):
        self.calls.append({**kwargs, "messages": list(kwargs["messages"])})  # snapshot
        return self.script.pop(0)


def test_loop_runs_tools_and_returns_report():
    tool = lambda i, name, inp: NS(type="tool_use", id=i, name=name, input=inp)
    script = [
        _resp("tool_use", tool("t1", "search_logs", {"service": "payments", "level": "ERROR"})),
        _resp("tool_use", tool("t2", "get_deploy_diff", {"deploy_id": "dep-302"})),
        _resp("end_turn", NS(type="text", text="ROOT CAUSE: dep-302 cut pool_size 20->2")),
    ]
    client = FakeClient(script)
    result = agent.triage("alert", client=client, verbose=False)

    assert "dep-302" in result["report"]
    assert result["steps"] == 3
    assert [t["tool"] for t in result["trace"]] == ["search_logs", "get_deploy_diff"]
    # the diff was actually fed back to the model
    last_user_msg = client.calls[2]["messages"][-1]["content"][0]
    assert "pool_size: 2" in last_user_msg["content"]


def test_step_budget_enforced():
    loop = [_resp("tool_use", NS(type="tool_use", id=f"t{i}", name="list_services", input={}))
            for i in range(agent.MAX_STEPS)]
    result = agent.triage("alert", client=FakeClient(loop), verbose=False)
    assert "inconclusive" in result["report"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
