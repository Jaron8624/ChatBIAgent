"""Run a Harness check from CI without exposing credentials in the report."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from harness.ci import run_ci_check  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="NexusMind Harness CI check")
    parser.add_argument(
        "--mode",
        choices=("preflight", "latest-gate", "experiment-gate"),
        required=True,
        help="Check dependencies or the gate for a completed experiment.",
    )
    parser.add_argument("--experiment-id")
    parser.add_argument("--commit")
    args = parser.parse_args()
    if args.mode == "experiment-gate" and not (args.experiment_id and args.commit):
        parser.error("experiment-gate requires --experiment-id and --commit")
    result = run_ci_check(args.mode, experiment_id=args.experiment_id, expected_commit=args.commit)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0 if result.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
