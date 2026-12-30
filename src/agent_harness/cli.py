import argparse
import json
import shlex
import shutil
import sys
from datetime import datetime
from functools import cache
from pathlib import Path

from agent_harness import HarnessError
from agent_harness.definitions import DEFAULTS
from agent_harness.evals import compare, evaluate, scorecard
from agent_harness.events import EventLog
from agent_harness.intake import from_intent, from_jira
from agent_harness.model import make_client
from agent_harness.pipelines import PIPELINES
from agent_harness.runtime import create_run, open_run
from agent_harness.trace import render
from agent_harness.workspace import deliver

MODES = ["shadow", "branch", "draft-pr"]
MODE_HELP = "how far the harness may go: local only, push a branch, or open a draft PR"


def main() -> None:
    parser = argparse.ArgumentParser(prog="agent-harness")
    commands = parser.add_subparsers(dest="command", required=True)

    init = commands.add_parser("init", help="copy the built-in agents into a config folder you can edit")
    init.add_argument("dir", type=Path)

    run = commands.add_parser("run", help="work one Jira bug ticket or one intent.md")
    run.add_argument("--repo", required=True, help="GitHub owner/name, or any URL or path git can clone")
    source = run.add_mutually_exclusive_group(required=True)
    source.add_argument("--jira", metavar="KEY", help="Jira bug ticket key")
    source.add_argument("--intent", metavar="PATH", help="intent.md path inside the repo")
    run.add_argument("--base", help="branch or commit to start from (default: the repo's default branch)")

    resume = commands.add_parser("resume", help="continue an interrupted run after its last passed stage")
    resume.add_argument("run_dir", type=Path)

    evals = commands.add_parser("eval", help="replay past bug tickets and write a scorecard")
    evals.add_argument("cases", type=Path, help="JSONL file of cases")
    evals.add_argument("--trials", type=int, default=1, help="runs per case; agents are not deterministic")

    trace = commands.add_parser("trace", help="print a run's timeline and per-agent totals")
    trace.add_argument("run_dir", type=Path)

    compare_cmd = commands.add_parser("compare", help="compare two eval scorecards")
    compare_cmd.add_argument("before", type=Path)
    compare_cmd.add_argument("after", type=Path)

    for command in (run, resume):
        command.add_argument("--mode", choices=MODES, default="shadow", help=MODE_HELP)
        command.add_argument("--auto-approve", action="store_true", help="skip human review of spec.md and plan.md")
    for command in (run, resume, evals):
        command.add_argument(
            "--model", required=True,
            help="provider:model for every agent that does not set its own, e.g. openai:<model-id>",
        )
        command.add_argument("--config", type=Path, metavar="DIR", help="folder of agents, skills, settings.json and mcp.json")
        command.add_argument(
            "--no-sandbox", action="store_true",
            help="run commands on this machine instead of in Docker (no isolation)",
        )

    args = parser.parse_args()
    if args.command == "init":
        if args.dir.exists():
            sys.exit(f"agent-harness: {args.dir} already exists")
        shutil.copytree(DEFAULTS, args.dir)
        (args.dir / "skills").mkdir()
        print(f"wrote {args.dir}; pass it with --config {args.dir}")
        return
    if args.command == "trace":
        print(render(EventLog(args.run_dir / "events.jsonl").read()))
        return
    if args.command == "compare":
        print(compare(json.loads(args.before.read_text()), json.loads(args.after.read_text())))
        return

    client_for = cache(make_client)
    run_dir = args.run_dir if args.command == "resume" else Path("runs") / datetime.now().strftime("%Y%m%d-%H%M%S")
    try:
        if args.command == "eval":
            results = evaluate(
                args.cases, args.model, client_for, run_dir, not args.no_sandbox, args.config, args.trials
            )
            card = scorecard(results, args.model)
            for case_id, case in card["cases"].items():
                print(f"{case_id}  {case['passed']}/{case['trials']}  {case['avg_tokens']} tokens  {', '.join(case['outcomes'])}")
            print(f"pass rate {card['pass_rate']:.0%} with {args.model}")
            (run_dir / "scorecard.json").write_text(json.dumps(card, indent=2))
            print(f"scorecard: {run_dir / 'scorecard.json'}")
            return
        if args.command == "run":
            create_run(
                run_dir, args.repo, args.base,
                (lambda root: from_jira(args.jira)) if args.jira else (lambda root: from_intent(root, args.intent)),
            )
        with open_run(
            run_dir=run_dir,
            default_model=args.model,
            client_for=client_for,
            use_docker=not args.no_sandbox,
            approve=(lambda path: "") if args.auto_approve else _ask_approval,
            config_dir=args.config,
        ) as run:
            PIPELINES[run.item.kind](run)
            print(deliver(run.root, run.item, args.mode, run_dir, run.state.base))
    except HarnessError as error:
        sys.exit(f"agent-harness: {error}{_next_steps(run_dir, args)}")


def _next_steps(run_dir: Path, args: argparse.Namespace) -> str:
    """The commands that apply to a stopped run, given how far it got."""
    steps = ""
    if (run_dir / "events.jsonl").is_file():
        steps += f"\ninspect: {shlex.join(['agent-harness', 'trace', str(run_dir)])}"
    if (run_dir / "state.json").is_file():
        resume = ["agent-harness", "resume", str(run_dir), "--model", args.model, "--mode", args.mode]
        resume += ["--config", str(args.config)] if args.config else []
        resume += ["--no-sandbox"] if args.no_sandbox else []
        resume += ["--auto-approve"] if args.auto_approve else []
        steps += f"\ncontinue: {shlex.join(resume)}"
    return steps


def _ask_approval(path: Path) -> str:
    print(f"\nReview {path}")
    answer = input("Approve? [y to approve, or type feedback for a retry]: ").strip()
    if answer.lower() in ("y", "yes"):
        return ""
    return answer or "Rejected without feedback; revise it."


if __name__ == "__main__":
    main()
