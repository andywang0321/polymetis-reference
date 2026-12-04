# M2B A/B runbook — replay the large streams through neodroid

This runbook replays the **large-amplitude** Polymetis reference streams
through the real `neodroid` station and compares trajectories. It is the
second M2 round; the small `hold`/`step`/`smooth` round stays as M2a evidence.

Inputs are the captures from
[`REFERENCE_RUNBOOK.md`](REFERENCE_RUNBOOK.md):
`archive/m2b/reference_recordings/poly_large_{step,smooth}_{r1,r2}.npz` (+ `.json`).
The minimum round is two replays (`neo_large_step_r1`, `neo_large_smooth_r1`,
one per stream); the `r2` replays are the repeat needed for the noise floor.
The replay design is frozen in `../../../neodroid/docs/m2.md`.

**Core rule:** the station is restarted **once per reference stream**, with
that stream's recorded `q[0]` as its position-mode reset pose. The driver runs
with `--no-align`. Replays of the same reference (`r1`, `r2`) reuse the same
station process because every `reset()` returns to the same configured pose.

---

## 1. Data layout (meaningful names, one directory per stream)

Create these on `bb8` (the `.npz`/`.json` recordings are written here):

```text
archive/m2b/ab/
  large_step/
    reference_start_q.json          # P1's q[0], used by the station
    neo_large_step_r1.{npz,json}
    neo_large_step_r2.{npz,json}
    poly_r1_vs_neo_r1.{md,json}     # headline A/B
    poly_r1_vs_poly_r2.{md,json}    # Polymetis run-to-run floor
    neo_r1_vs_neo_r2.{md,json}      # neodroid run-to-run floor
    neo_large_step_track_r1.{npz,json}   # follow-up target-tracking diagnostic
    poly_r1_vs_neo_track.{md,json}
  large_smooth/
    ... same names ...
```

`ab/` is git-ignored. Keep the reference recordings under
`archive/m2b/reference_recordings/` and send both directories back.

---

## 2. Preconditions

- [ ] The M2B reference captures exist and were accepted (no abort, start
      error ≤ 0.05 rad).
- [ ] **Polymetis is stopped**; the container is gone; no FCI client owns the
      arm. Never run Polymetis and `artoo` together.
- [ ] E-stop in hand, workspace clear, FCI active, Desk load 1.1 kg.
- [ ] `artoo.toml` on `bb8` matches the station (IP, payload, cameras).
- [ ] The station runs this repo's current `main` (M2.2 reset-pose code).

---

## 3. Environment on `bb8`

One interpreter does both sides: the neodroid venv has `threepio` + numpy, and
`polyref` is pure Python.

```bash
cd /home/andy/polymetis-reference
export PYTHONPATH=/home/andy/polymetis-reference
PY=/home/andy/neodroid/.venv/bin/python
mkdir -p archive/m2b/ab/large_step archive/m2b/ab/large_smooth
```

---

## 4. `large_step` A/B

### 4.1 Extract P1's start pose and start the station

```bash
cd /home/andy/polymetis-reference
Q=$($PY -c "import json, numpy as np; print(json.dumps(np.load('archive/m2b/reference_recordings/poly_large_step_r1.npz')['q'][0].tolist()))")
printf '%s\n' "$Q" > archive/m2b/ab/large_step/reference_start_q.json
cat archive/m2b/ab/large_step/reference_start_q.json
```

Start the station in a second shell, with **that** pose:

```bash
cd /home/andy/neodroid
.venv/bin/artoo --config artoo.toml --reset-joints "$(cat /home/andy/polymetis-reference/archive/m2b/ab/large_step/reference_start_q.json)"
```

Wait for `artoo: serving on ws://... at 15 Hz`. Do not start a second station
or a second client.

### 4.2 Check the start poses before replaying

The neodroid side is exact by construction (the station reset target is
`poly_large_step_r1.q[0]`, and the driver aborts if it lands more than 0.01 rad
away). The two Polymetis runs are not exact: each starts from the same
**commanded** pose, but the position reset has a ~0.02–0.03 rad residual that
varies slightly. Record the actual offsets now, because the `poly_r1_vs_poly_r2`
noise floor uses relative divergence for exactly this reason:

```bash
cd /home/andy/polymetis-reference
$PY - <<'PY'
import numpy as np
for stream in ("large_step", "large_smooth"):
    p1 = np.load(f"archive/m2b/reference_recordings/poly_{stream}_r1.npz")["q"][0]
    p2 = np.load(f"archive/m2b/reference_recordings/poly_{stream}_r2.npz")["q"][0]
    print(stream, "max |q0_r1 - q0_r2| =", round(float(np.max(np.abs(p1 - p2))), 5), "rad")
PY
```

If that difference is above 0.01 rad, say so in the session note; do not
"fix" it by editing the recordings.

### 4.3 Replay `r1` and `r2` (same station, no restart)

In the validation shell:

```bash
cd /home/andy/polymetis-reference
$PY -m polyref.neo_record \
  --ref archive/m2b/reference_recordings/poly_large_step_r1.npz \
  --host 127.0.0.1 --port 50051 \
  --out archive/m2b/ab/large_step/neo_large_step_r1 --yes --no-align \
  --notes "M2b large step neo r1; ref poly_large_step_r1; payload 1.1 kg; franky 2.1.0+libfranka.0.9.2"

$PY -m polyref.neo_record \
  --ref archive/m2b/reference_recordings/poly_large_step_r1.npz \
  --host 127.0.0.1 --port 50051 \
  --out archive/m2b/ab/large_step/neo_large_step_r2 --yes --no-align \
  --notes "M2b large step neo r2; ref poly_large_step_r1; payload 1.1 kg; franky 2.1.0+libfranka.0.9.2"
```

Accept each replay before continuing:

- exit 0, `completed == 298`, `aborted: false`;
- `align.initial_error_rad` ≈ 0.0005 rad (the station reset landed on P1's
  `q[0]`). If it is ~0.02 rad, the station was started with the wrong pose;
  stop it, re-extract `Q` from **this** reference, restart, rerun.

Stop the station (Ctrl-C, wait for `artoo: stopped`) before the smooth stream.

### 4.4 Compare

```bash
cd /home/andy/polymetis-reference
$PY -m polyref.compare.cli \
  --ref archive/m2b/reference_recordings/poly_large_step_r1.npz \
  --new archive/m2b/ab/large_step/neo_large_step_r1.npz \
  --out archive/m2b/ab/large_step/poly_r1_vs_neo_r1 --skip 2 \
  --criteria config/m2b_criteria.json

# Run these two only if you recorded the repeats (r2/n2):
$PY -m polyref.compare.cli \
  --ref archive/m2b/reference_recordings/poly_large_step_r1.npz \
  --new archive/m2b/reference_recordings/poly_large_step_r2.npz \
  --out archive/m2b/ab/large_step/poly_r1_vs_poly_r2 --skip 2 \
  --criteria config/m2b_criteria.json

$PY -m polyref.compare.cli \
  --ref archive/m2b/ab/large_step/neo_large_step_r1.npz \
  --new archive/m2b/ab/large_step/neo_large_step_r2.npz \
  --out archive/m2b/ab/large_step/neo_r1_vs_neo_r2 --skip 2 \
  --criteria config/m2b_criteria.json
```

---

## 5. `large_smooth` A/B

Repeat §4 with `large_smooth` substituted everywhere:

```bash
cd /home/andy/polymetis-reference
Q=$($PY -c "import json, numpy as np; print(json.dumps(np.load('archive/m2b/reference_recordings/poly_large_smooth_r1.npz')['q'][0].tolist()))")
printf '%s\n' "$Q" > archive/m2b/ab/large_smooth/reference_start_q.json
```

Restart the station with the smooth pose:

```bash
cd /home/andy/neodroid
.venv/bin/artoo --config artoo.toml --reset-joints "$(cat /home/andy/polymetis-reference/archive/m2b/ab/large_smooth/reference_start_q.json)"
```

Then replay and compare (the stream is 450 ticks / 30 s):

```bash
cd /home/andy/polymetis-reference
$PY -m polyref.neo_record \
  --ref archive/m2b/reference_recordings/poly_large_smooth_r1.npz \
  --host 127.0.0.1 --port 50051 \
  --out archive/m2b/ab/large_smooth/neo_large_smooth_r1 --yes --no-align \
  --notes "M2b large smooth neo r1; ref poly_large_smooth_r1; payload 1.1 kg; franky 2.1.0+libfranka.0.9.2"

$PY -m polyref.neo_record \
  --ref archive/m2b/reference_recordings/poly_large_smooth_r1.npz \
  --host 127.0.0.1 --port 50051 \
  --out archive/m2b/ab/large_smooth/neo_large_smooth_r2 --yes --no-align \
  --notes "M2b large smooth neo r2; ref poly_large_smooth_r1; payload 1.1 kg; franky 2.1.0+libfranka.0.9.2"

$PY -m polyref.compare.cli \
  --ref archive/m2b/reference_recordings/poly_large_smooth_r1.npz \
  --new archive/m2b/ab/large_smooth/neo_large_smooth_r1.npz \
  --out archive/m2b/ab/large_smooth/poly_r1_vs_neo_r1 --skip 2 \
  --criteria config/m2b_criteria.json

# Run these two only if you recorded the repeats (r2/n2):
$PY -m polyref.compare.cli \
  --ref archive/m2b/reference_recordings/poly_large_smooth_r1.npz \
  --new archive/m2b/reference_recordings/poly_large_smooth_r2.npz \
  --out archive/m2b/ab/large_smooth/poly_r1_vs_poly_r2 --skip 2 \
  --criteria config/m2b_criteria.json

$PY -m polyref.compare.cli \
  --ref archive/m2b/ab/large_smooth/neo_large_smooth_r1.npz \
  --new archive/m2b/ab/large_smooth/neo_large_smooth_r2.npz \
  --out archive/m2b/ab/large_smooth/neo_r1_vs_neo_r2 --skip 2 \
  --criteria config/m2b_criteria.json
```

Stop the station when the smooth replay pair is done.

---

## 6. How to read the reports (pre-registered)

The comparator's `verdict` applies the **absolute envelope** thresholds in
`config/m2b_criteria.json` (max 0.05 rad, RMS 0.02 rad; timing, no late
actions, no abort). Those are deliberately looser than M2a's 0.02/0.005
because this round commands 4× the motion; they are a sanity envelope, not the
go/no-go on their own.

The `Relative divergence (start pose removed)` section is the report's
trajectory comparison. Read these three values:

| value | rule |
|---|---|
| `rms_fraction` | ≤ 0.20 |
| `max_fraction` | ≤ 0.50 |
| `trend.last_over_first` | ≤ 2.0 (no growing divergence after the transient) |

And compare the cross-stack difference with the run-to-run floor:

- `poly_r1_vs_neo_r1.relative.overall_rms_rad` should be no more than
  **2× max(`poly_r1_vs_poly_r2.relative.overall_rms_rad`,
  `neo_r1_vs_neo_r2.relative.overall_rms_rad`)**, or within 0.005 rad of it,
  whichever is larger.
- The same comparison for `max_rad`.

If the cross-stack difference is materially above both floors, or the
`trend.last_over_first` exceeds 2.0, the large-amplitude envelope is not
parity and the write-up must say so. Do not adjust gains or criteria after
seeing the data. If a run hits a safety guard, record it; a guard trip is a
result, not a failed test.

The verdict is not the whole decision, but the report files are the evidence:
send back all `archive/m2b/ab/**/*.{md,json}` and the `neo_*.{npz,json}` recordings.
If the velocity-action reports fail, run §7 before drawing a controller
conclusion; that replay removes the feedback confound.

---

## 7. Follow-up: target-tracking replay

The first M2B run replayed the reference `v_action` stream exactly. That stream
is Polymetis' **own closed-loop correction**, so on the neodroid plant the
station target becomes `q_d = q_neo + 0.2 * v_ref`, which depends on the
neodroid pose. A residual position offset after a step therefore persists and
can grow; the reports are a velocity-action stress test, not a clean
controller-target comparison.

The `--track-target` mode sends, at every tick,

```text
v = clip((reference.q_d[k] - q_live) / 0.2, -1, 1)
```

so the station is commanded toward the reference's **absolute** `q_d`. It
reuses the existing reference captures; only neodroid replays are new.

Start each stream's station exactly as in §4.1 / §5: reset pose = that
stream's P1 `q[0]`, driver `--no-align`. One station process per reference
stream. Run one replay per stream (repeat if you want a noise floor):

```bash
cd /home/andy/polymetis-reference
$PY -m polyref.neo_record \
  --ref archive/m2b/reference_recordings/poly_large_step_r1.npz \
  --host 127.0.0.1 --port 50051 \
  --out archive/m2b/ab/large_step/neo_large_step_track_r1 --yes --no-align --track-target \
  --notes "M2b track-target step r1; ref poly_large_step_r1; payload 1.1 kg"

$PY -m polyref.compare.cli \
  --ref archive/m2b/reference_recordings/poly_large_step_r1.npz \
  --new archive/m2b/ab/large_step/neo_large_step_track_r1.npz \
  --out archive/m2b/ab/large_step/poly_r1_vs_neo_track --skip 2 \
  --criteria config/m2b_criteria.json

$PY -m polyref.neo_record \
  --ref archive/m2b/reference_recordings/poly_large_smooth_r1.npz \
  --host 127.0.0.1 --port 50051 \
  --out archive/m2b/ab/large_smooth/neo_large_smooth_track_r1 --yes --no-align --track-target \
  --notes "M2b track-target smooth r1; ref poly_large_smooth_r1; payload 1.1 kg"

$PY -m polyref.compare.cli \
  --ref archive/m2b/reference_recordings/poly_large_smooth_r1.npz \
  --new archive/m2b/ab/large_smooth/neo_large_smooth_track_r1.npz \
  --out archive/m2b/ab/large_smooth/poly_r1_vs_neo_track --skip 2 \
  --criteria config/m2b_criteria.json
```

Read:

- `replay_mode` must be `track-target`;
- `target_tracking.max_target_error_rad` must be small (≤ 0.005 rad). If it is
  larger, the reference target step exceeded 0.2 rad/tick and the station
  normalized the action; the target-tracking test is not valid for that tick.
- The `target` section should now be near zero (the two recordings carry the
  same absolute target), and the relative/absolute divergence is a controller
  tracking comparison rather than feedback amplification. Apply the same
  pre-registered M2B rules; a pass here can conclude M2B with the caveat that
  the velocity-action replay is a stress test. A fail here points at a real
  controller/tracking difference and should be investigated before M3.

## 8. Failure table

| symptom | likely cause | action |
|---|---|---|
| driver exits 4 with `start pose error ... > 0.01 rad` | station not restarted with **this stream's** `--reset-joints` pose, or a stale station from the previous stream | stop it, re-extract `Q` from this reference, restart, rerun |
| `align.initial_error_rad` ≈ 0.02 rad while the other runs are ≈ 0.0005 | reused the previous stream's `Q` | restart with the correct `Q`; do not just rerun the driver |
| `connection refused` | station not running / wrong port | start `artoo`; the station port here is 50051 |
| driver aborts on `reset` | station error/reflex | send station log; clear the reflex in Desk; retry once, then stop |
| replay aborts partway | station z-floor/joint/step guard or tick mismatch | send the partial `.json` + station log; do not disable the guards |
| `late_action` warning | client missed the 15 Hz deadline | stop; close other CPU load; retry; count in the report |
| compare `lengths differ` | partial replay | check `n_ticks_completed`; rerun only after the abort cause is fixed |
| arm moves to the wrong pose at reset | stale station process (one reset pose per process) | restart the station for each **reference stream**; replays of the same reference may reuse it |
| Polymetis server still running | FCI owner conflict | stop the container; only one FCI client at a time |

---

## 9. What to send back

- `archive/m2b/ab/large_step/**` and `archive/m2b/ab/large_smooth/**` (reports, neo
  recordings, start-pose JSON), including the `*_track_*` follow-up files;
- the reference `archive/m2b/reference_recordings/*.json` start blocks and checksums;
- driver JSON stdout for every replay (includes `completed`, `aborted`,
  `late_actions`);
- any station reflex/abort text.
