# Runbook: one Polymetis reference session on the DROID arm

This runbook captures the reference controller (Polymetis) on the real arm so
the `neodroid` rebuild can be compared against it. It is written to be
followed top to bottom; every step has an expected result and a failure
action.

**Status.** The dev-machine steps (section 3) are reproduced [V]. The robot
steps (sections 2, 4, 5) are untested [R] — if a step fails in a way this
runbook does not cover, stop and write down the exact command and the full
output before changing anything.

**Time.** Image build 30–60 min (once). Container smoke 10 min (no arm). Arm
session 20–30 min.

---

## 0. Why the recorder must run on `bb8`

Yes: run it on `bb8`, inside the reference container, next to the Polymetis
server.

- The Polymetis Python client loads a compiled `libtorchscript_pinocchio.so`
  built against the container's conda Pinocchio, and sends TorchScript
  policies over gRPC. It cannot be installed from PyPI, so it lives in the
  pinned container.
- The recorder updates the target twice per tick-ish over gRPC. Running it
  on the same host as the server keeps that hop on loopback; running it over
  the lab network would add jitter to the very timing we are recording.
- The client's forward kinematics (used by the z-floor guard) must use the
  same URDF/model as the server.

The recorder is a thin client; the 1 kHz controller runs in the Polymetis
server. Nothing in this runbook needs GPU or the inference machine.

---

## 1. Safety and preconditions

Check every box before starting the container with a real arm.

- [x] The **e-stop is in your hand**; the workspace is clear; nobody is in
      the cell.
- [x] The arm is in **FCI mode**: Desk → joints unlocked, FCI active.
- [x] The Desk **end-effector load** is set to the DROID payload (Robotiq
      2F-85 + wrist ZED-mini). Gravity is compensated by the control box; a
      wrong load appears as a static torque offset in every comparison.
- [x] **No other FCI client is running**: stop `artoo`/`neodroid`, any old
      Polymetis server, and any Desk motion session.
- [x] The gripper is **open** and grasping nothing.
- [x] You know the arm's FCI address (default `172.16.0.2`). It must match
      `robot_ip` in the mounted `franka_hardware.yaml`.
- [x] `bb8` has the RT kernel and the realtime group (see
      `n-droids/franka_setup.md` if unsure).

Do not skip the `hold` session (section 5.2). It is the cheapest check for a
wrong payload or a bad gravity configuration, and it is the failure that most
often looks like a controller bug later.

---

## 2. Build the reference image (once)

The image is DROID's own recipe. It pins the old Polymetis that still has
`start_cartesian_impedance`, builds libfranka **0.9.0** (DROID's pin), and
creates the `polymetis-local` conda environment.

```bash
git clone https://github.com/droid-dataset/droid.git
cd droid
git log -1 --oneline          # record the commit in your notes
# 33ae6a6

docker build -t droid_nuc_panda \
  -f .docker/nuc/Dockerfile.nuc_panda .
```

Expected: the build ends with a successful `pip3 install -e .`; `docker
images` lists `droid_nuc_panda`. The Dockerfile already sets
`ROBOT_TYPE=panda` and `LIBFRANKA_VERSION=0.9.0`; the runtime config you
mount controls the robot IP.

If the build fails in the conda step, do not "fix" it by installing modern
Polymetis. Re-run the build and capture the failing layer's log.

---

## 3. Dev-machine dry run (no robot) — do this first [V]

On your development machine, inside `validation/polymetis_reference`:

```bash
uv sync --group dev
uv run python -m unittest discover -s polyref/tests -t .
uv run ruff check polyref
uv run mypy polyref
```

Expected: `Ran 49 tests ... OK`, `All checks passed!`, `Success: no issues
found`.

Then a full recorder session against the in-memory arm:

```bash
uv run polyref --fake --mode step --yes --out /tmp/fake_step
```

Expected: exit code 0, `Saved 200 ticks -> /tmp/fake_step.npz`, and a JSON
summary. This proves the recorder, recording format, and CLI without any
hardware.

---

## 4. Container smoke, no arm (10 min) [R]

This proves the image, the pinned environment, the gRPC path, and the
recorder CLI before the arm is involved.

```bash
# from the DROID repo root; mount the toolkit at /work
docker run -it --rm \
  --privileged --network=host --cap-add=SYS_NICE \
  --ulimit rtprio=99 --ulimit memlock=102400 \
  -v /dev:/dev \
  -v "$PWD/config/panda/franka_hardware.yaml:/app/droid/fairo/polymetis/polymetis/conf/robot_client/franka_hardware.yaml" \
  -v "$HOME/neodroid/validation/polymetis_reference:/work" \
  droid_nuc_panda bash
```

Inside the container, **shell 1**: check the environment.

```bash
source /root/miniconda3/etc/profile.d/conda.sh && conda activate polymetis-local
cd /work
python -m polyref.preflight --env
```

Expected: `python 3.8.x`, `numpy <2`, `torch 1.13.x`, `polymetis 0.2`.

**Optional plumbing smoke (mock mode).** Make a copy of the config with
`mock: true`, launch the server with that copy, and run a short hold. In mock
mode the simulated state stays at zero, so this checks the wiring, not
motion. Use `--skip-preflight --no-z-check --no-reset`:

```bash
sed 's/mock: false/mock: true/' \
  /app/droid/fairo/polymetis/polymetis/conf/robot_client/franka_hardware.yaml \
  > /tmp/franka_mock.yaml
python /app/droid/fairo/polymetis/polymetis/python/scripts/launch_robot.py \
  robot_client=franka_hardware \
  robot_client.executable_cfg.mock=true
# in shell 2:
python -m polyref.cli --mode hold --no-reset --no-z-check --skip-preflight \
  --ticks 15 --yes --out /tmp/mock_hold
```

Expected: the recorder exits 0 and writes `/tmp/mock_hold.npz` with 15
ticks. Stop shell 1 with Ctrl-C. If `Port unavailable`, something stale owns
50051: `pkill -9 -f 'run_server|franka_panda_cl'`.

---

## 5. Arm session (the real thing) [R]

### 5.1 Start the controller

Use the same `docker run` command as section 4 (without the mock override),
mounted with the repo's `config/panda/franka_hardware.yaml`.

**Shell 1** — start Polymetis:

```bash
source /root/miniconda3/etc/profile.d/conda.sh && conda activate polymetis-local
launch_robot.py robot_client=franka_hardware
```

Expected: `Starting server`, then `Starting robot client...`, then no
exception. If it prints `Unable to connect to robot`, the arm is not in FCI
mode or `robot_ip` is wrong. Leave this shell running.

**Shell 2** — enter the same container:

```bash
docker exec -it <container-id> bash
source /root/miniconda3/etc/profile.d/conda.sh && conda activate polymetis-local
cd /work
python -m polyref.preflight
```

Expected:

```
[PASS] controller gains: Kq/Kqd/Kx/Kxd match DROID's config
[PASS] control rate: metadata hz=1000
[PASS] robot state: state readable, error_code=0
[PASS] joint range: all joints inside the hardware range
[PASS] controller idle: no policy running
[PASS] reset distance: X.XX rad from the DROID reset pose
PASS
```

If any line is FAIL, stop and fix it before recording; the failure table in
section 7 says how.

### 5.2 `hold` — gravity and payload acceptance (10 s)

```bash
python -m polyref.cli --mode hold --duration 10 \
  --out /work/reference_recordings/poly_hold --yes
```

Expected: exit 0, `Saved 150 ticks`. The arm should sit still. Check the sag:

```bash
python - <<'PY'
import numpy as np
from polyref.recording import load
rec, _ = load("/work/reference_recordings/poly_hold.npz")
sag = np.max(np.abs(rec.q[-1] - rec.q[0]))
print("max |q_end - q_start| =", round(float(sag), 4), "rad")
PY
```

Acceptance: **sag < 0.02 rad**. If larger, the Desk end-effector load is
wrong or the arm needs gravity calibration; stop and fix that first. Do not
change the controller gains to hide it.

### 5.3 `step` — step response

```bash
python -m polyref.cli --mode step \
  --out /work/reference_recordings/poly_step --yes
```

Expected: exit 0, no abort, `error_ticks: 0`, phases start
`step:j1+, step:j1+:return, ...`. Watch the arm: each step should move and
settle without a reflex. Stop if the arm shakes violently or a reflex fires;
the recorder will save whatever it has.

### 5.4 `smooth` — moving target

```bash
python -m polyref.cli --mode smooth --duration 20 \
  --out /work/reference_recordings/poly_smooth --yes
```

Expected: exit 0; `timing.rate_hz` close to 15; no reflex. This is the
closest synthetic analogue of a policy commanding a moving target.

### 5.5 `replay` — optional, only with a DROID action stream

You need an action stream file: `.npz` with `joint_velocity` (N,7), or a raw
DROID `trajectory.h5` with `action/joint_velocity`. Start at half scale:

```bash
python -m polyref.cli --mode replay --episode /work/episodes/ep_000.npz \
  --replay-scale 0.5 --out /work/reference_recordings/poly_replay --yes
```

Expected: exit 0. Re-run at `--replay-scale 1.0` only if the half-scale run
was clean.

### 5.6 Stop

Ctrl-C in shell 1 stops the client and kills the server via its cleanup
handler. If the process is stuck:

```bash
pkill -9 -f 'run_server|franka_panda_cl'
```

Then exit the container. The arm will be left where it is; that is expected.

---

## 6. Collect the data and hand it off

```bash
docker cp <container-id>:/work/reference_recordings ./reference_recordings
```

Send back the whole directory. The `.json` files matter as much as the
`.npz`: they carry the gains the server actually served, the safety settings,
the timing, and any abort reason.

The later A/B replays each recording's `q_d` through `neodroid` and runs:

```bash
uv run polyref-compare --ref poly_hold.npz --new neodroid_hold.npz --out ab_hold
```

---

## 7. Failure table

| symptom | likely cause | action |
|---|---|---|
| `could not import torch/polymetis` | wrong conda env | `conda activate polymetis-local` |
| `could not connect ... launch_robot.py` | server not running / wrong port | check shell 1; `ss -ltnp \| grep 50051` |
| `Unable to connect to robot` in shell 1 | FCI not active, wrong `robot_ip`, another client holds the arm | Desk: FCI active; check the mounted YAML; stop other clients |
| preflight `controller gains` FAIL | wrong `franka_hardware.yaml` mounted | mount DROID's `config/panda/franka_hardware.yaml` |
| preflight `control rate` FAIL | config not DROID's | same |
| preflight `robot state` FAIL (`error_code`) | arm in reflex / user-stop | clear it in Desk (enabling device, acknowledge), re-run |
| preflight `joint range` FAIL | arm parked on a joint limit | move it toward the reset pose in Desk, re-run |
| preflight `controller idle` FAIL | stale policy | Ctrl-C shell 1, restart it |
| `move_to_joint_positions failed` | reset pose unreachable / not in FCI | move closer in Desk; re-run |
| recording aborts with `target step` | replay stream too aggressive | lower `--replay-scale` |
| recording aborts with `flange z` | trajectory goes toward the table | stop; choose a different episode or use synthetic modes |
| recording aborts with `failed command` | packet drops / RT problem | check container flags (`SYS_NICE`, rtprio/memlock); re-run |
| `sag > 0.02 rad` in hold | wrong Desk EE load | fix the load; do not touch gains |
| `Port unavailable` | stale server | `pkill -9 -f 'run_server\|franka_panda_cl'` |
| `libfranka: ... preempted` | something else touched the arm | stop other clients; re-run |

---

## 8. Do not

- Do not run another FCI client while Polymetis owns the arm.
- Do not install modern Polymetis; it does not have the API this recorder
  calls.
- Do not change `--rate`; it must stay 15 Hz.
- Do not skip `hold`; it validates gravity and payload.
- Do not start `replay` at scale 1.0.
- Do not "fix" a hold sag by changing gains; fix the payload/gravity
  configuration.
- Do not run the DROID GUI or data collection at the same time.
