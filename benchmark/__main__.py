"""Usage: python -m benchmark --help (from the assessor checkout)."""

import argparse
import json
import sys
from pathlib import Path

from . import study


def main():
    parser = argparse.ArgumentParser(
        description="Offline controller; never starts a model or executes a submission."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="list scorable workflows")
    commands.add_parser("list-outcomes", help="list outcomes-v1 modeling families")
    p = commands.add_parser(
        "plan", help="freeze matched slots in a NEW external directory"
    )
    p.add_argument("run", type=Path)
    p.add_argument(
        "identity", type=Path, help="JSON recording pinned participant identities"
    )
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--repeats", type=int)
    p.add_argument("--tasks", nargs="+")
    p.add_argument("--pilot", action="store_true")
    p.add_argument(
        "--handoff",
        action="store_true",
        help="fixed two-workflow artifact study; requires --seed 0",
    )
    p.add_argument(
        "--supplied",
        action="store_true",
        help="24-slot matched experiment with the relevant skill supplied directly; no native discovery",
    )
    p.add_argument(
        "--compare",
        nargs=2,
        metavar=("PREVIOUS", "CANDIDATE"),
        help="compare two committed native skill releases and an empty control; six cases per workflow by default",
    )
    p.add_argument(
        "--outcomes",
        action="store_true",
        help="run Protocol 5 (outcomes-v1) open-ended artifact-evaluated modeling benchmarks",
    )
    p.add_argument(
        "--deadline",
        type=int,
        help="per-slot deadline in seconds (outcomes-v1 only; default 1800)",
    )
    p.add_argument(
        "--purpose",
        choices=("regression", "held-out"),
        help="case provenance for a revision comparison (default: regression)",
    )
    p = commands.add_parser(
        "first-message",
        help="write the exact supplied- or revision-study first user message as UTF-8 bytes",
    )
    p.add_argument("run", type=Path)
    p.add_argument("slot")
    p = commands.add_parser(
        "blind-packet",
        help="assessor-only arm-blinded outcomes for qualitative diagnosis",
    )
    p.add_argument("run", type=Path)
    p = commands.add_parser(
        "export",
        help="assemble ONE participant workspace; transfer it to a separate worker",
    )
    p.add_argument("run", type=Path)
    p.add_argument("slot")
    p.add_argument("destination", type=Path)
    p = commands.add_parser(
        "start", help="reserve one slot after operator preflight; does NOT launch it"
    )
    p.add_argument("run", type=Path)
    p.add_argument("slot")
    p.add_argument(
        "evidence", type=Path, help="trusted operator evidence JSON; see README"
    )
    p = commands.add_parser(
        "finish", help="record one terminal outcome; never overwrites"
    )
    p.add_argument("run", type=Path)
    p.add_argument("slot")
    p.add_argument(
        "status",
        choices=[
            "submitted",
            "timeout",
            "agent_error",
            "infrastructure",
            "unavailable",
        ],
    )
    p.add_argument("--seconds", type=float, required=True)
    p.add_argument(
        "--reference",
        required=True,
        help="retained operator transcript/evidence identifier",
    )
    p.add_argument("--answer", type=Path)
    p.add_argument(
        "--handoff-file",
        type=Path,
        help="separate handoff.json from the operator inbox",
    )
    p.add_argument(
        "--submission-dir",
        type=Path,
        help="participant output/ directory copy in operator inbox (outcomes-v1)",
    )
    p = commands.add_parser(
        "report", help="report all assigned pairs, including unknowns"
    )
    p.add_argument("run", type=Path)
    a = parser.parse_args()
    try:
        match a.command:
            case "list":
                out = sorted(study.TASKS)
            case "list-outcomes":
                out = sorted(study.outcomes.outcome_tasks())
            case "plan":
                out = study.plan(
                    a.run,
                    study.load(a.identity),
                    a.seed,
                    a.repeats,
                    a.tasks,
                    a.pilot,
                    a.handoff,
                    a.supplied,
                    compare=a.compare,
                    purpose=a.purpose,
                    outcomes_mode=a.outcomes,
                    deadline_seconds=a.deadline,
                )
            case "first-message":
                sys.stdout.buffer.write(study.first_message(a.run, a.slot))
                return
            case "blind-packet":
                out = study.blind_packet(a.run)
            case "export":
                policy = study.export(a.run, a.slot, a.destination)
                out = {"prepared": str(a.destination)}
                if policy is not None:
                    out["mount_policy"] = policy
            case "start":
                study.start(a.run, a.slot, study.load(a.evidence))
                out = {"reserved": a.slot, "launched": False}
            case "finish":
                out = study.finish(
                    a.run,
                    a.slot,
                    a.status,
                    a.seconds,
                    a.reference,
                    a.answer,
                    a.handoff_file,
                    submission_dir=a.submission_dir,
                )
            case "report":
                out = study.report(a.run)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"benchmark: {exc}\n")
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
