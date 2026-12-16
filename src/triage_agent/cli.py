"""Command-line entry point, installed as the `triage` command (see pyproject.toml)."""

import sys

from dotenv import load_dotenv

from triage_agent.agent import triage
from triage_agent.config import PROJECT_ROOT

DEFAULT_ALERT = "ALERT: checkout-service 5xx rate > 5% since 14:03 UTC"


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")  # real env vars take precedence

    alert = " ".join(sys.argv[1:]) or DEFAULT_ALERT
    print(f"Investigating: {alert}\n", file=sys.stderr)
    result = triage(alert)
    print(result["report"])
    print(f"\n-- {result['steps']} steps, {result['seconds']}s, "
          f"{result['usage']['input_tokens']} in / {result['usage']['output_tokens']} out tokens",
          file=sys.stderr)


if __name__ == "__main__":
    main()
