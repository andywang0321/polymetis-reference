# A/B runbook — replay the Polymetis reference through neodroid

This is the M2 go/no-go session. It replays the recorded Polymetis action
streams through the real `neodroid` station, records the resulting
trajectories, and runs the comparator with a pass/fail verdict. The design and
criteria are frozen in `../neodroid/docs/m2.md`.

Time: one station start plus three short sessions (`hold` ~10 s, `smooth`
~20 s, `step` ~14 s) and three report runs. The arm moves during all three.

Inputs (on `bb8`): `reference_recordings/poly_{hold,step,smooth}.npz`
captured 2026-12-03 (checksums in `SESSIONS.md`).

The toolchain (driver + comparator) was smoke-tested on the dev machine by
replaying `poly_hold` against the fake station: 150/150 ticks recorded, report
written, self-comparison PASS. The reference-vs-fake verdict fails by design
because the fake plant is not the arm; only the `bb8` run is evidence.

---

## 1. Preconditions

- [ ] E-stop in hand, workspace clear, nobody in the cell.
- [ ] Arm in FCI mode (Desk), end-effector load 1.1 kg (the reference setting).
- [ ] No Polymetis server, no DROID GUI, no other FCI client.
- [ ] `artoo.toml` on `bb8` matches the reference station (IP, payload, cameras;
      cameras are not recorded in the A/B but the station opens them at start).
- [ ] The current `artoo` main is running the M1 code and the two M1 checks
      passed (see `docs/hardware-deploy.md` in the neodroid repo).

Stop the station and fix the environment if any box above is unchecked.

## 2. Environment on `bb8`

The neodroid venv already has `threepio` + numpy; `polyref` is pure Python, so
one interpreter can do both.

```bash
cd /home/andy/polymetis-reference
export PYTHONPATH=/home/andy/polymetis-reference
PY=/home/andy/neodroid/.venv/bin/python
mkdir -p ab
```

## 3. Start the station

```bash
cd /home/andy/neodroid
.venv/bin/artoo --config artoo.toml
```

Wait for `serving on ws://... at 15 Hz`. Leave it running.

## 4. Replay and compare, in this order

Run from the validation repo (the directory with the reference recordings).
Each replay starts with `reset()`, then prepositions to the reference
recording's start pose (a few small moves, tolerance 0.005 rad) so both runs
begin from the same state; `--no-align` skips that for debugging. The driver
prompts for confirmation unless `--yes` is passed; keep the e-stop in hand.

**Hold (zero motion, safest).**

```bash
$PY -m polyref.neo_record --ref reference_recordings/poly_hold.npz \
  --host 127.0.0.1 --port 50051 --out ab/neo_hold --yes \
  --notes "M2 hold; payload 1.1 kg; franky 2.1.0+libfranka.0.9.2"

$PY -m polyref.compare.cli --ref reference_recordings/poly_hold.npz \
  --new ab/neo_hold.npz --out ab/hold --skip 2
```

**Smooth (moving target, ~20 s).**

```bash
$PY -m polyref.neo_record --ref reference_recordings/poly_smooth.npz \
  --host 127.0.0.1 --port 50051 --out ab/neo_smooth --yes \
  --notes "M2 smooth; payload 1.1 kg; franky 2.1.0+libfranka.0.9.2"

$PY -m polyref.compare.cli --ref reference_recordings/poly_smooth.npz \
  --new ab/neo_smooth.npz --out ab/smooth --skip 2
```

**Step (largest motion).**

```bash
$PY -m polyref.neo_record --ref reference_recordings/poly_step.npz \
  --host 127.0.0.1 --port 50051 --out ab/neo_step --yes \
  --notes "M2 step; payload 1.1 kg; franky 2.1.0+libfranka.0.9.2"

$PY -m polyref.compare.cli --ref reference_recordings/poly_step.npz \
  --new ab/neo_step.npz --out ab/step --skip 2
```

Stop the station with Ctrl-C afterwards (`artoo: stopped`).

## 5. What to send back

- `ab/neo_{hold,smooth,step}.{npz,json}`
- `ab/{hold,smooth,step}.{md,json}`
- the driver's JSON stdout from each replay (it includes `completed`,
  `aborted`, and any abort reason)
- any reflex/abort text from the station.

The `.json` reports contain the `verdict` section; the `.md` is the readable
summary. The comparator exits 0 whenever it produced a report, even if the
verdict is FAIL — the verdict, not the exit code, is the go/no-go signal. Do
not adjust gains or criteria based on the first run; if a check fails, send the
report and we decide whether it is a controller problem or a threshold that
needs recalibrating.

## 6. Failure table

| symptom | likely cause | action |
|---|---|---|
| driver: `connection refused` | station not running / wrong port | start `artoo`, check port in `artoo.toml` |
| driver: `threepio` missing | wrong interpreter | use the neodroid `.venv` python from §2 |
| driver aborts with a station `error` | reflex, tick mismatch, or a bad action | send the JSON + station log; reset and retry once, then stop |
| compare: `verdict.pass` false with small `max_abs_q` | criteria tuned too tightly | send the report; tune criteria only after reviewing all three streams |
| replay length mismatch | station aborted early | check `aborted`/`abort_reason` in the replay `.json` |
| arm does not move on step | reset/reflex before the session | re-run the M1 `hardware_check.py`, then retry |
| driver aborts with `align` in the reason | the arm cannot reach the reference start pose within 60 ticks | check the station reset/reflex, then retry; `--align-tolerance 0.01` if the pose is just outside tolerance |

Only one client and one FCI owner at a time. Never run Polymetis alongside
`artoo`.
