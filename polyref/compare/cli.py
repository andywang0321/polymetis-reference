"""``polyref-compare``: compare a Polymetis reference run with a neodroid run."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

from .. import droid
from ..recording import Recording, load
from .law import law_check
from .report import write_json, write_markdown, write_plots
from .stats import compare


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare a Polymetis reference recording with a neodroid recording.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--ref", required=True, help="Polymetis reference .npz.")
    parser.add_argument("--new", required=True, help="neodroid .npz.")
    parser.add_argument("--out", default="ab_report", help="Report prefix (.md/.json/.png).")
    parser.add_argument("--horizon", type=int, default=100, help="Ticks used for torque/agreement stats.")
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


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    pair = _load_pair((args.ref, args.new))
    if pair is None:
        return 3
    reference, replacement, ref_meta, new_meta = pair
    if len(reference) != len(replacement):
        print(f"note: lengths differ (ref={len(reference)}, new={len(replacement)})")
    comparison = compare(
        reference,
        replacement,
        args.horizon,
        law_checks=_law_checks(args, reference, replacement),
        metas=(ref_meta, new_meta),
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_markdown(out.with_suffix(".md"), comparison)
    write_json(out.with_suffix(".json"), comparison)
    if args.plots:
        write_plots(out, reference, replacement, min(len(reference), len(replacement)))
    print(f"Wrote {out.with_suffix('.md')} and {out.with_suffix('.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
