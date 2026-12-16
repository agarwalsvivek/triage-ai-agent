"""Tool tests: each tool runs against the planted incident in data/ (no API key needed)."""

from triage_agent import tools


def test_list_services():
    assert tools.list_services() == '["checkout", "inventory", "payments"]'


def test_search_logs_filters_level_and_pattern():
    out = tools.search_logs("payments", pattern="pool", level="ERROR")
    assert out.count("\n") == 3 and "exhausted" in out


def test_search_logs_rejects_path_traversal():
    assert tools.search_logs("../deploys").startswith("error:")


def test_bad_args_returned_as_error_not_raised():
    out, is_err = tools.run_tool("get_deploy_diff", {"wrong": 1})
    assert is_err and "bad arguments" in out
