"""Command-line entry points for the evaluation harness."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from contract_analysis.core.config import load_env_files
from contract_analysis.evaluation.adjudication import AdjudicationQueue, apply_adjudication_labels
from contract_analysis.evaluation.policies import load_golden_key, load_policy, expected_issues_from_key
from contract_analysis.evaluation.runner import compare_run_directories, run_evaluation
from contract_analysis.evaluation.scoring import score_run


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m contract_analysis.evaluation",
        description="Reproducible contract-analysis evaluation harness.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Run selected benchmark contracts through the existing analysis pipeline.")
    run.add_argument("--contracts", default="all", help="Comma-separated PDF names or stems, or 'all'.")
    run.add_argument("--repeats", type=int, default=1)
    run.add_argument("--model", default=os.environ.get("CONTRACT_ANALYSIS_MODEL", "gpt-5.4-mini"))
    run.add_argument("--reasoning-effort", default=os.environ.get("CONTRACT_ANALYSIS_REASONING_EFFORT", "low"))
    run.add_argument("--summary-model", default=os.environ.get("CONTRACT_ANALYSIS_SUMMARY_MODEL", "gpt-4.1-mini"))
    run.add_argument("--company-policy", type=Path, default=None)
    run.add_argument("--human-scenario", default="leave_unresolved")
    run.add_argument("--policy", default="original", choices=["original", "expanded", "original-v1", "expanded-v1"])
    run.add_argument("--dataset-dir", type=Path, default=None)
    run.add_argument("--golden-key", type=Path, default=None)
    run.add_argument("--output-dir", type=Path, default=Path(".runtime/evals"))
    run.add_argument("--run-id", default=None)

    score = sub.add_parser("score", help="Score a captured run against a supplied golden key.")
    score.add_argument("--run-dir", type=Path, required=True)
    score.add_argument("--golden-key", type=Path, required=True)
    score.add_argument("--policy", default="original")
    score.add_argument("--adjudication", type=Path, default=None)

    compare = sub.add_parser("compare", help="Compare evaluation output directories without overwriting them.")
    compare.add_argument("run_dirs", nargs="+", type=Path)

    adjudicate = sub.add_parser("adjudicate", help="Apply human adjudication labels to unmatched findings.")
    adjudicate.add_argument("--queue", type=Path, required=True)
    adjudicate.add_argument("--labels", type=Path, required=True)
    adjudicate.add_argument("--output", type=Path, required=True)
    return parser


def _split_contracts(raw: str) -> list[str]:
    if raw.strip().lower() == "all":
        return ["all"]
    return [item.strip() for item in raw.split(",") if item.strip()]


async def _run(args: argparse.Namespace) -> int:
    load_env_files()
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        print("OPENAI_API_KEY is required for live evaluation runs.", file=sys.stderr)
        return 2
    result = await run_evaluation(
        output_root=args.output_dir,
        contracts=_split_contracts(args.contracts),
        repeats=args.repeats,
        model=args.model,
        reasoning_effort=args.reasoning_effort,
        summary_model=args.summary_model,
        company_policy_path=args.company_policy,
        human_scenario=args.human_scenario,
        policy_name=args.policy,
        dataset_dir=args.dataset_dir,
        golden_key_path=args.golden_key,
        run_id=args.run_id,
        api_key=api_key,
    )
    print(json.dumps({"run_dir": result["run_dir"], "session_count": result["summary"]["session_count"]}, indent=2))
    return 0


def _score(args: argparse.Namespace) -> int:
    policy = load_policy(args.policy)
    key = load_golden_key(args.golden_key)
    sessions_path = args.run_dir / "sessions.json"
    if not sessions_path.is_file():
        print(f"sessions.json not found in {args.run_dir}", file=sys.stderr)
        return 2
    sessions = json.loads(sessions_path.read_text(encoding="utf-8"))
    labels = None
    if args.adjudication is not None:
        labels = json.loads(args.adjudication.read_text(encoding="utf-8"))
    scored = []
    for session in sessions:
        expected = expected_issues_from_key(
            key,
            policy_id=policy.policy_id,
            document=session.get("document"),
        )
        capture = session.get("capture") or {}
        card = score_run(
            policy=policy,
            expected_issues=expected,
            final_findings=capture.get("final_findings") or [],
            pre_human_findings=capture.get("pre_human_findings") or [],
            human_review_items=capture.get("human_review_items_final") or [],
            adjudication_labels=labels,
        )
        scored.append({"analysis_id": session.get("analysis_id"), "document": session.get("document"), "scores": card.model_dump(mode="json")})
    output = args.run_dir / f"scores-{policy.policy_version}.json"
    output.write_text(json.dumps(scored, indent=2), encoding="utf-8")
    print(json.dumps({"wrote": str(output), "sessions": len(scored)}, indent=2))
    return 0


def _compare(args: argparse.Namespace) -> int:
    print(json.dumps(compare_run_directories(args.run_dirs), indent=2))
    return 0


def _adjudicate(args: argparse.Namespace) -> int:
    queue = AdjudicationQueue.model_validate(json.loads(args.queue.read_text(encoding="utf-8")))
    labels = json.loads(args.labels.read_text(encoding="utf-8"))
    updated = apply_adjudication_labels(queue, labels, label_source="human_adjudication")
    args.output.write_text(json.dumps(updated.model_dump(mode="json"), indent=2), encoding="utf-8")
    print(json.dumps({"wrote": str(args.output), "pending": updated.pending_count}, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "run":
        return asyncio.run(_run(args))
    if args.command == "score":
        return _score(args)
    if args.command == "compare":
        return _compare(args)
    if args.command == "adjudicate":
        return _adjudicate(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
