"""Mini Incident Triage Agent.

Given an alert, the agent investigates local logs and deploy history with
read-only tools, then writes a short root-cause summary with evidence.

Usage:
    uv run triage "ALERT: checkout-service 5xx rate > 5% since 14:03 UTC"
"""
