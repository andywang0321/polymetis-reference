# Polymetis reference session — DROID controller A/B

A one-off validation toolkit, not part of the shipped control package. It
captures ground truth from the controller DROID actually used (Polymetis
`HybridJointImpedanceControl`) on the real arm, so the `neodroid`/`artoo`
rebuild can be compared against it instead of argued about.

It records, at every 15 Hz tick: measured joint positions and velocities, the
absolute joint target sent to the controller, the controller's torque before
and after the safety layer, measured motor torques, latency, command-success
flags, and timestamps. The recorded `q_d` sequence is the input for the later
A/B run.

**Status.** Dev-machine tooling, tests, and the uv workflow are reproduced
[V]. One full hardware session was executed on `bb8` on 2026-12-03 (`hold`,
`step`, `smooth`; `replay` skipped) — see [`SESSIONS.md`](SESSIONS.md) for the
measured results and artifact checksums.

- **M2 A/B session?** Read [`AB_RUNBOOK.md`](AB_RUNBOOK.md) (replay the
  reference streams through `neodroid`, compare, go/no-go).
- **New to this?** Read [`RUNBOOK.md`](RUNBOOK.md) and follow it top to
  bottom. It covers the container build, the no-arm smoke test, the arm
  session, expected outputs, and a failure table.
- **What did the hardware session produce?** [`SESSIONS.md`](SESSIONS.md)
  records every capture, its provenance, checksums, and data-quality caveats.
- **Just want the model of the work?** `polyref/droid.py` and
  `polyref/law.py` hold DROID's constants and controller law;
  `polyref/recording.py` holds the on-disk format.

---

## Quickstart (development machine, no robot)

```bash
uv sync --group dev
uv run python -m unittest discover -s polyref/tests -t .
uv run polyref --fake --mode step --yes --out /tmp/fake_step
```

`--fake` uses an in-memory arm, so this exercises the full recorder,
recording format, and CLI without hardware. It writes `/tmp/fake_step.npz`
and `/tmp/fake_step.json`.

The proving command (what CI should run) is `scripts/check.sh`.

## Running on the robot

The recorder runs on `bb8`, inside the reference container, next to the
Polymetis server. See [`RUNBOOK.md`](RUNBOOK.md) §4–§6 for the exact docker
commands, the preflight, and the session order (`hold` → `step` → `smooth` →
optional `replay`).

Inside the container, after activating the conda environment:

```bash
cd /work
python -m polyref.preflight          # read-only checks; must print PASS
./scripts/run.sh --mode hold --duration 10 --out reference_recordings/poly_hold --yes
```

---

## Why uv manages this project but not the robot environment

`uv` owns everything in this directory: the lockfile, the dev tools, the
tests, the comparator, and the recorder's small dependency surface.

The Polymetis stack itself cannot come from `uv`/PyPI. The pinned client
loads a compiled `libtorchscript_pinocchio.so` that is built against the
container's conda Pinocchio, and the server needs a source-built libfranka
0.9.0. Those are conda/C++ artifacts. So the split is:

| layer | managed by | where |
|---|---|---|
| this toolkit, tests, reports | `uv` (`pyproject.toml`, `uv.lock`) | any machine |
| Polymetis + libfranka + Pinocchio | DROID's Dockerfile (conda + CMake) | `bb8`, container |

The recorder still runs within `uv`'s project on a development machine; on
the robot it runs from the mounted directory with the container's Python
(`scripts/run.sh`), which already has `numpy`, `torch`, and `polymetis`.

---

## Layout

| path | one idea |
|---|---|
| `polyref/droid.py` | DROID constants and the action→target convention |
| `polyref/law.py` | DROID's controller law, recomputed offline |
| `polyref/arm.py` | the arm boundary (protocol + data types) |
| `polyref/polymetis_arm.py` | the Polymetis adapter |
| `polyref/fake_arm.py` | in-memory arm for tests and `--fake` |
| `polyref/session.py` | the 15 Hz session loop |
| `polyref/recording.py` | on-disk format, validation, statistics |
| `polyref/streams.py`, `smooth.py`, `replay.py`, `stream_factory.py` | target streams |
| `polyref/preflight.py` | read-only checks before touching the arm |
| `polyref/cli.py` | `polyref` recorder CLI (composition root) |
| `polyref/compare/` | statistics, offline law check, report |
| `polyref/tests/` | 49 unit and architecture tests |
| `scripts/` | `check.sh` (dev) and `run.sh` (inside the container) |

## Commands

| command | what it does |
|---|---|
| `uv run python -m unittest discover -s polyref/tests -t .` | the test suite |
| `uv run ruff check polyref && uv run mypy polyref` | lint and types |
| `uv run polyref --mode ... --dry-run` | print the session plan |
| `uv run polyref --fake ...` | full session against the in-memory arm |
| `uv run polyref-preflight --env` | host/torch/polymetis versions |
| `uv run polyref-preflight` | read-only preflight against the robot client |
| `uv run polyref-compare --ref ... --new ... --out ...` | the A/B report |

Optional extras: `uv sync --extra h5` (replay raw DROID `.h5`),
`--extra law` (`--urdf` law check), `--extra plots` (`--plots`).

## Recording format

One `<name>.npz` (compressed arrays, no pickle) plus `<name>.json`
(human-readable metadata). Arrays are indexed by the 15 Hz tick. The
alignment caveat — a tick's recorded torque reflects the previous tick's
target — is applied by the comparator. See `polyref/recording.py` for the
column table.
