"""Command-line interface for judge-check.

Usage
-----
    judge-check --outputs out.jsonl [--fail-under 0.7] [--aggregate min|mean]
                [--calibration PATH|none] [--format text|json|md]
                [--output REPORT]

    judge-check collect --calibration-out judged.jsonl \\
                --endpoint https://api.openai.com/v1 --model gpt-4o-mini \\
                [--repeats 2] [--both-orders]

    judge-check calibration            # print the shipped calibration set path
    judge-check references             # print the cited literature

Exit codes (analyse)
--------------------
    0  aggregate score >= --fail-under          (PASS)
    1  aggregate score <  --fail-under, or no    (FAIL)
       sub-score was computable
    2  usage / input error
"""

from __future__ import annotations

import argparse
import sys
from typing import List, Optional

from . import __version__
from .check import _resolve_calibration
from .data_loader import CALIBRATION_PATH, load_references
from .metrics import analyze, load_jsonl
from .report import render_json, render_markdown, render_text


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="judge-check",
        description=(
            "Offline reliability sanity-check for an LLM-as-a-judge: "
            "self-consistency, position bias, verbosity bias and cross-lingual "
            "agreement. A diagnostic, not a certification."
        ),
    )
    p.add_argument("--version", action="version", version=f"judge-check {__version__}")
    sub = p.add_subparsers(dest="command")

    # Default (analyse) options live on the top-level parser too, so
    # `judge-check --outputs x.jsonl` works without naming the subcommand.
    _add_analyze_args(p)

    analyze_p = sub.add_parser("analyze", help="analyse a judge-output JSONL")
    _add_analyze_args(analyze_p)

    collect_p = sub.add_parser(
        "collect",
        help="collect live judgments from an OpenAI-compatible endpoint",
    )
    collect_p.add_argument("--calibration", default="shipped",
                           help="calibration JSONL to judge (default: shipped set)")
    collect_p.add_argument("--calibration-out", required=True,
                           help="write collected judgments here (JSONL)")
    collect_p.add_argument("--endpoint", required=True,
                           help="OpenAI-compatible base URL, e.g. https://api.openai.com/v1")
    collect_p.add_argument("--model", required=True, help="judge model id")
    collect_p.add_argument("--api-key", default=None,
                           help="API key (default: $OPENAI_API_KEY)")
    collect_p.add_argument("--repeats", type=int, default=1,
                           help="judgments per (item, order) for self-consistency")
    collect_p.add_argument("--both-orders", action="store_true",
                           help="also judge B/A order to measure position bias")

    sub.add_parser("calibration", help="print the shipped calibration set path")
    sub.add_parser("references", help="print the cited literature")

    return p


def _add_analyze_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--outputs", "-o", help="judge-output JSONL to analyse")
    p.add_argument("--fail-under", type=float, default=0.7,
                   help="minimum aggregate score to pass (default 0.7)")
    p.add_argument("--aggregate", choices=("min", "mean"), default="min",
                   help="how to combine sub-scores (default: min / weakest-link)")
    p.add_argument("--calibration", default="shipped",
                   help="calibration JSONL for the cross-lingual metric; "
                        "'shipped' (default), a path, or 'none'")
    p.add_argument("--format", choices=("text", "json", "md"), default="text",
                   help="report format (default text)")
    p.add_argument("--output", default=None,
                   help="write the report to a file instead of stdout")


def _run_analyze(args: argparse.Namespace) -> int:
    if not args.outputs:
        sys.stderr.write("judge-check: --outputs is required\n")
        return 2
    try:
        records = load_jsonl(args.outputs)
    except (OSError, ValueError) as exc:
        sys.stderr.write(f"judge-check: {exc}\n")
        return 2

    calib_arg = None if str(args.calibration).lower() == "none" else args.calibration
    try:
        calibration = _resolve_calibration(calib_arg)
    except (OSError, ValueError) as exc:
        sys.stderr.write(f"judge-check: calibration: {exc}\n")
        return 2

    report = analyze(
        records,
        calibration=calibration,
        fail_under=args.fail_under,
        aggregate=args.aggregate,
    )

    if args.format == "json":
        text = render_json(report)
    elif args.format == "md":
        text = render_markdown(report)
    else:
        text = render_text(report)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
        summary = "PASS" if report.passed else "FAIL"
        sys.stderr.write(f"judge-check: {summary} (report written to {args.output})\n")
    else:
        print(text)

    return 0 if report.passed else 1


def _run_collect(args: argparse.Namespace) -> int:
    # Imported lazily so the network/collection path never loads during normal
    # offline analysis or when its optional dependency is absent.
    from .collect import collect_to_file

    try:
        n = collect_to_file(
            calibration=args.calibration,
            out_path=args.calibration_out,
            endpoint=args.endpoint,
            model=args.model,
            api_key=args.api_key,
            repeats=args.repeats,
            both_orders=args.both_orders,
        )
    except Exception as exc:  # network / config errors surfaced cleanly
        sys.stderr.write(f"judge-check collect: {exc}\n")
        return 2
    sys.stderr.write(
        f"judge-check: wrote {n} judgments to {args.calibration_out}\n"
    )
    return 0


def _run_references() -> int:
    for ref in load_references():
        authors = ref.get("authors", "")
        print(f"- {authors} ({ref.get('year')}). {ref['title']}.")
        print(f"    {ref['url']}  [accessed {ref.get('accessed')}]")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "collect":
        return _run_collect(args)
    if args.command == "calibration":
        print(CALIBRATION_PATH)
        return 0
    if args.command == "references":
        return _run_references()
    # default / "analyze"
    return _run_analyze(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
