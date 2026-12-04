# M2B reference runbook — large-amplitude Polymetis captures

This runbook records the **large-amplitude** Polymetis reference streams for
the second M2 A/B round. It replaces the small `hold`/`step`/`smooth` round for
the purpose of envelope testing. `hold` is deliberately omitted: gravity and
payload were already accepted, and this round asks whether the two controllers
stay close when the same action stream moves the arm 3–4× farther and faster.

The design and decision rules are frozen in
`../../../neodroid/docs/m2.md`; the replay side is
[`AB_RUNBOOK.md`](AB_RUNBOOK.md).

**Status (2026-12-03).** Prepared, not yet executed. The image, container
procedure, preflight, and failure modes below were all exercised in the
small-amplitude session recorded in [`SESSIONS.md`](../../SESSIONS.md). The new
streams use the same recorder with the added `--start-joints`,
`--step-hold-ticks`, `--step-settle-ticks`, `--smooth-amplitude-scale`, and
`--smooth-frequency-scale` options.

---

## 0. What is being recorded

| stream | command shape | length | why |
|---|---|---|---|
| `large_step` | 0.20 rad single-joint steps, 12 ticks held, 10 settle | 298 ticks / 19.9 s | 4× the old step amplitude; larger transient and torque-rate demand |
| `large_smooth` | 4× amplitude, 2× frequency, sum of sinusoids | 450 ticks / 30 s | 4× position range and 2× speed; closer to a policy sweeping the workspace |

Both start from the **same commanded start pose**, `config/m2b_start_pose.json`
(the DROID reset pose), via the recorder's `--start-joints`. Each stream is
recorded **twice** (`r1`, `r2`) with the same command and seed so the pair is a
run-to-run noise floor. The minimum round is the two `r1` runs (one `large_step`,
one `large_smooth`); `r2` is the cheap repeat that makes a noise floor, and is
strongly recommended.

Why not a stretched start pose: the DROID reset pose is the only pose whose
safety envelope is already proven on this cell. The larger amplitude already
increases the dynamic demand; a stretched start is a separate follow-up that
needs its own low-amplitude safety check. The start pose is a file, so that
follow-up will not require a code change.

The target-tracking follow-up in
[`AB_RUNBOOK.md`](AB_RUNBOOK.md) §7 reuses these captures; no new
Polymetis reference session is needed for it.

---

## 1. Machines and paths

| what | where |
|---|---|
| validation repo on `bb8` | `/home/andy/polymetis-reference` |
| recorder working directory inside the container | `/work` (bind mount of the repo) |
| reference image | `droid_reference` (already built) |
| output directory | `/work/archive/m2b/reference_recordings/` → host `/home/andy/polymetis-reference/archive/m2b/reference_recordings/` |
| start pose | `/work/config/m2b_start_pose.json` |
| criteria (for the later replay) | `/work/config/m2b_criteria.json` |

---

## 2. Safety and preconditions

- [ ] E-stop in your hand; workspace clear; nobody in the cell.
- [ ] Arm in **FCI mode** (Desk: joints unlocked, FCI active).
- [ ] Desk end-effector load **1.1 kg**, CoM `[0, 0, 0.057]` m, inertia
      `diag(0.0028, 0.0031, 0.0006)` kg·m², identity flange transform,
      collision model `None`. Keep it identical to every other A/B session.
- [ ] No other FCI client: stop `artoo`, any old Polymetis server, any Desk
      motion session.
- [ ] Gripper open and grasping nothing.
- [ ] `bb8` is on the RT kernel; the container flags below are the validated
      ones.

The arm will move more than in the small round. Keep the e-stop in hand for the
whole session; do not leave the cell while a recording is running.

---

## 3. Start the container and the reference controller

Use the same image and flags as the small session. The image entrypoint is
already `/bin/bash`; do **not** append `bash`.

```bash
docker run -it --rm --name droid_ref \
  --privileged --network=host --cap-add=SYS_NICE \
  --ulimit rtprio=99 --ulimit memlock=102400 \
  -v /dev:/dev \
  -v /home/andy/polymetis-reference:/work \
  droid_reference
```

**Shell 1** (inside the container) — start the 1 kHz client:

```bash
source /root/miniconda3/etc/profile.d/conda.sh && conda activate polymetis-local
launch_robot.py robot_client=franka_hardware
```

Expected: `Starting server`, then `Starting robot client...`, then quiet.
Leave this shell running.

**Shell 2** — preflight:

```bash
docker exec -it droid_ref bash
source /root/miniconda3/etc/profile.d/conda.sh && conda activate polymetis-local
cd /work
python -m polyref.preflight
```

Expected: all six checks PASS. Stop and fix the robot/load before recording if
any line is FAIL.

---

## 4. Record the four reference runs

Create the output directory first:

```bash
mkdir -p /work/reference_recordings/m2b
```

### 4.1 `large_step` r1 (required)

```bash
python -m polyref.cli --mode step \
  --step-amplitude 0.20 --step-hold-ticks 12 --step-settle-ticks 10 \
  --start-joints /work/config/m2b_start_pose.json \
  --out /work/archive/m2b/reference_recordings/poly_large_step_r1 --yes \
  --notes "M2b large step r1; amp 0.20 rad; start droid reset; payload 1.1 kg; image droid_reference"
```

Expected: exit 0, `Saved 298 ticks`, `completed_ticks: 298`, `aborted: false`.
Watch the arm: each step should move and settle without a reflex. The first
step is the largest transient; stop if the arm shakes violently, a reflex
fires, or the tool approaches the table.

### 4.2 `large_step` r2 (repeatability)

Run the **same command** with `_r2`:

```bash
python -m polyref.cli --mode step \
  --step-amplitude 0.20 --step-hold-ticks 12 --step-settle-ticks 10 \
  --start-joints /work/config/m2b_start_pose.json \
  --out /work/archive/m2b/reference_recordings/poly_large_step_r2 --yes \
  --notes "M2b large step r2; amp 0.20 rad; start droid reset; payload 1.1 kg; image droid_reference"
```

### 4.3 `large_smooth` r1 (required)

```bash
python -m polyref.cli --mode smooth --duration 30 \
  --smooth-amplitude-scale 4 --smooth-frequency-scale 2 --seed 7 \
  --start-joints /work/config/m2b_start_pose.json \
  --out /work/archive/m2b/reference_recordings/poly_large_smooth_r1 --yes \
  --notes "M2b large smooth r1; 4x amplitude 2x frequency; seed 7; start droid reset; payload 1.1 kg; image droid_reference"
```

Expected: exit 0, `Saved 450 ticks`, `completed_ticks: 450`, `aborted: false`,
`timing.rate_hz` close to 15. The arm should sweep continuously but stay
inside the proven workspace; stop if the z-floor or joint-margin guard aborts.

### 4.4 `large_smooth` r2 (repeatability)

```bash
python -m polyref.cli --mode smooth --duration 30 \
  --smooth-amplitude-scale 4 --smooth-frequency-scale 2 --seed 7 \
  --start-joints /work/config/m2b_start_pose.json \
  --out /work/archive/m2b/reference_recordings/poly_large_smooth_r2 --yes \
  --notes "M2b large smooth r2; 4x amplitude 2x frequency; seed 7; start droid reset; payload 1.1 kg; image droid_reference"
```

### 4.5 Accept each recording before the next

Each `.json` must show the start gate and the stream settings:

```bash
python - <<'PY'
import json
for name in ("poly_large_step_r1", "poly_large_step_r2",
             "poly_large_smooth_r1", "poly_large_smooth_r2"):
    m = json.load(open(f"/work/archive/m2b/reference_recordings/{name}.json"))
    print(name, {
        "planned": m.get("n_ticks_planned"),
        "completed": m.get("completed_ticks"),
        "aborted": m.get("aborted"),
        "start_error_rad": m.get("start", {}).get("error_rad"),
        "stream": m.get("stream"),
    })
PY
```

Acceptance for every run:

- `aborted` is `false` and `completed == planned`;
- `start_error_rad <= 0.05` (the position reset normally leaves 0.02–0.03 rad,
  so this is a wrong-pose/gross-reset check, not a precision claim);
- `stream` shows the intended amplitude/frequency/step settings;
- no reflex, no abort, no joint-limit or z-floor trip.

Checksum what you keep:

```bash
cd /work/reference_recordings/m2b
sha256sum poly_large_step_r1.npz poly_large_step_r2.npz \
  poly_large_smooth_r1.npz poly_large_smooth_r2.npz
```

---

## 5. Stop

Ctrl-C in shell 1 stops the client and kills the server via its cleanup
handler. If it is stuck:

```bash
pkill -9 -f 'run_server|franka_panda_cl'
```

Then exit the container. The arm stays where it is; that is expected.

---

## 6. What to send back

- `/home/andy/polymetis-reference/archive/m2b/reference_recordings/*.{npz,json}`
- the `sha256sum` output;
- any abort/reflex text from the station or the container.

Do **not** edit the recorded files or the start pose after recording. The
neodroid side resets to each reference's recorded `q[0]`; if a file is
re-recorded, the replay must use the new file and its new `q[0]`.

---

## 7. Failure table

| symptom | likely cause | action |
|---|---|---|
| `start pose error ... > 0.05 rad` | wrong/missing start file, or the arm did not reach the reset pose | check `start.measured_q0` in the JSON; confirm `config/m2b_start_pose.json`; re-run from Desk-near the pose. Do not add `--no-reset` to hide it |
| abort `target step ... > 0.25 rad` | the 0.20 rad command plus tracking lag crossed the guard | stop; re-run at `--step-amplitude 0.18` and record that change in the notes; do not raise `--max-step` |
| abort `flange z ... below floor` | the larger excursion took the tool toward the table | stop; do not disable the z-floor; reduce step amplitude to 0.15 or use `--mode smooth` only, and record the reason |
| abort `joint ... outside the joint-limit margin` | start pose/limit near the workspace edge | inspect `start.measured_q0`; keep the DROID reset start; do not shrink `--joint-margin` |
| `robot error_code != 0` / reflex | contact, torque, or velocity limit | clear in Desk, inspect the arm, then decide whether the amplitude is too large |
| `command_ok` false on a few isolated ticks | Polymetis packet-drop heuristic | ignore unless the 5-consecutive abort fires; `error_code` stays 0 |
| `Port unavailable` | stale server | `pkill -9 -f 'run_server\|franka_panda_cl'` |
| `Unable to connect to robot` | FCI off / another client holds the arm | Desk FCI active; stop other clients |
| `sag > 0.02 rad` in any run | wrong Desk payload | fix the 1.1 kg load; do not tune gains |

Do not change the controller gains, the 15 Hz rate, or the start pose between
`r1` and `r2`. The pair is only a noise floor if the command is identical.
