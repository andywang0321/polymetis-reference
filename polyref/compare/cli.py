"""``polyref-compare``: compare a Polymetis reference run with a neodroid run."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

from .. import droid
from ..recording import Recording, load
from .criteria import load_criteria
from .law import law_check
from .report import write_json, write_markdown, write_plots
from .stats import CompareOptions, Comparison, compare


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare a Polymetis reference recording with a neodroid recording.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--ref", required=True, help="Polymetis reference .npz.")
    parser.add_argument("--new", required=True, help="neodroid .npz.")
    parser.add_argument("--out", default="ab_report", help="Report prefix (.md/.json/.png).")
    parser.add_argument("--horizon", type=int, default=100, help="Ticks used for torque/agreement stats.")
    parser.add_argument("--skip", type=int, default=0, help="Drop the first N ticks (startup transient).")
    parser.add_argument("--criteria", default=None, help="JSON file overriding the default criteria.")
    parser.add_argument("--urdf", default=None, help="Optional URDF for the offline law check.")
    parser.add_argument("--ee-frame", default=droid.EE_LINK_NAME, help="EE frame name in the URDF.")
    parser.add_argument("--plots", action="store_true", help="Also write PNG plots.")
    return parser


def _load_pair(paths: tuple) -> Optional[tuple]:
    try:
        reference, ref_meta = load(Path(paths[0]))
        replacement, new_meta = load(Path(paths[1]))
    except Exception as exc:
        print(f"error: could not load recordings: {exc}", file=sys.stderr)
        return None
    return reference, replacement, ref_meta, new_meta


def _law_checks(args: argparse.Namespace, reference: Recording, replacement: Recording) -> Optional[dict]:
    if not args.urdf:
        return None
    return {
        "reference": law_check(reference, args.urdf, args.ee_frame, args.horizon),
        "replacement": law_check(replacement, args.urdf, args.ee_frame, args.horizon),
    }


def _fail(problems: Sequence[str]) -> int:
    for problem in problems:
        print(f"error: {problem}", file=sys.stderr)
    return 2


def _skip_problem(skip: int, n_ticks: int) -> Optional[str]:
    if skip < 0:
        return f"--skip must be non-negative, got {skip}"
    if skip >= n_ticks:
        return f"--skip={skip} drops every tick (the shorter recording has {n_ticks})"
    return None


def _write_outputs(
    args: argparse.Namespace, comparison: Comparison, reference: Recording, replacement: Recording
) -> None:
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_markdown(out.with_suffix(".md"), comparison)
    write_json(out.with_suffix(".json"), comparison)
    if args.plots:
        write_plots(out, reference, replacement, min(len(reference), len(replacement)))
    print(f"Wrote {out.with_suffix('.md')} and {out.with_suffix('.json')}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    criteria, problems = load_criteria(args.criteria)
    if problems:
        return _fail(problems)
    pair = _load_pair((args.ref, args.new))
    if pair is None:
        return 3
    reference, replacement, ref_meta, new_meta = pair
    if len(reference) != len(replacement):
        print(f"note: lengths differ (ref={len(reference)}, new={len(replacement)})")
    skip_problem = _skip_problem(args.skip, min(len(reference), len(replacement)))
    if skip_problem is not None:
        return _fail([skip_problem])
    options = CompareOptions(
        horizon=args.horizon,
        skip=args.skip,
        criteria=criteria,
        law_checks=_law_checks(args, reference, replacement),
        ref_meta=ref_meta,
        new_meta=new_meta,
    )
    _write_outputs(args, compare(reference, replacement, options), reference, replacement)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
