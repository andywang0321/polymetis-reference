"""CLI argument groups for the replay driver."""

from __future__ import annotations

import argparse

from .neo_replay import MAX_ALIGN_TICKS


def alignment_args(parser: argparse.ArgumentParser) -> None:
    """The alignment, start-pose gate and replay-mode flags."""
    parser.add_argument(
        "--max-align-ticks",
        type=int,
        default=MAX_ALIGN_TICKS,
        help=f"Start-pose alignment tick budget (default {MAX_ALIGN_TICKS}).",
    )
    parser.add_argument(
        "--max-start-error",
        type=float,
        default=0.01,
        help="Abort when the post-reset pose is farther than this from reference.q[0] [rad].",
    )
    parser.add_argument(
        "--track-target",
        action="store_true",
        help="Send a correction toward the reference absolute q_d instead of replaying reference v_action.",
    )
