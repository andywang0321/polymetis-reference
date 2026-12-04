# Runbook: one Polymetis reference session on the DROID arm

This runbook captures the reference controller (Polymetis) on the real arm so
the `neodroid` rebuild can be compared against it. It is written to be
followed top to bottom; every step has an expected result and a failure
action.

**Status (2026-12-03).** Fully executed on `bb8`. The image builds (12/12
layers, 560 s), the container checks and preflight work, and the arm session
(`hold` → `step` → `smooth`) completed with no aborts. `replay` (§5.5) was
skipped because no DROID action stream was available. See
[`SESSIONS.md`](../../SESSIONS.md) for measured results, artifact checksums, and the
two data-quality caveats (startup timing artifact, Polymetis `command_ok`
heuristic). If a future step fails in a way this runbook does not cover, stop
and write down the exact command and the full output before changing
anything.

**Machines and paths.**

| what | where |
|---|---|
| toolkit + recorder (`polyref`) | `/home/andy/polymetis-reference` on `bb8` (git repo `polymetis-reference`) |
| DROID clone (only needed for Option B / config provenance) | `/home/andy/droid` on `bb8` (commit `33ae6a6`) |
| reference image | `droid_reference` on `bb8` |
| inside the container | toolkit mounted at `/work`; conda env `polymetis-local` under `/root/miniconda3` |

**Time.** Image build ~10 min (observed; already done). Container smoke
10 min (no arm). Arm session 20–30 min.

---

## 0. Why the recorder must run on `bb8`

Yes: run it on `bb8`, inside the reference container, next to the Polymetis
server.

- The Polymetis Python client loads a compiled `libtorchscript_pinocchio.so`
  built against the container's conda Pinocchio, and sends TorchScript
  policies over gRPC. It cannot be installed from PyPI, so it lives in the
  pinned container.
- The recorder updates the target over gRPC every tick. Running it on the
  same host as the server keeps that hop on loopback; running it over the lab
  network would add jitter to the very timing we are recording.
- The client's forward kinematics (used by the z-floor guard) must use the
  same URDF/model as the server.

The recorder is a thin client; the 1 kHz controller runs in the Polymetis
server. Nothing here needs GPU or the inference machine.

---

## 1. Safety and preconditions

Check every box before starting the container with a real arm.

- [x] The **e-stop is in your hand**; the workspace is clear; nobody is in
      the cell.
- [x] The arm is in **FCI mode**: Desk → joints unlocked, FCI active.
- [x] The Desk **end-effector load** is set. On this station it is
      **mass 1.1 kg**, CoM `[0, 0, 0.057]` m, inertia
      `diag(0.0028, 0.0031, 0.0006)` kg·m², identity flange transform,
      collision model `None`. This is DROID's 0.9 kg Robotiq config plus
      ~0.2 kg for the wrist ZED-mini and mount; it is the physically correct
      value here. **Keep it identical for both sides of the A/B** and write it
      into the session note. (DROID's published config is 0.9 kg with the same
      CoM/inertia; the ~0.2 kg difference is a known, small plant difference.)
- [x] **No other FCI client is running**: stop `artoo`/`neodroid`, any old
      Polymetis server, and any Desk motion session.
- [x] The gripper is **open** and grasping nothing.
- [x] The arm's FCI address is `172.16.0.2`, matching `robot_ip` in
      `docker/config/franka_hardware.yaml` (baked into the image). If the arm
      address ever changes, edit that file and rebuild.
- [x] `bb8` has the RT kernel and the realtime group (see
      `n-droids/franka_setup.md` if unsure).

Do not skip the `hold` session (section 5.2). It is the cheapest check for a
wrong payload or a bad gravity configuration, and it is the failure that most
often looks like a controller bug later.

---

## 2. The reference image (already built; rebuild recipe)

The image was built on `bb8` from
`/home/andy/polymetis-reference/docker/Dockerfile.reference`. It is derived
from DROID's recipe at commit `33ae6a6` with three deliberate changes:

- Miniconda pinned to `Miniconda3-py310_23.11.0-2` (pre-2024; `-latest` now
  needs glibc ≥ 2.28 and bionic has 2.27);
- fairo fetched at the commit DROID's submodule pins (`0a01a7f`), shallow;
- DROID's application package and `dm_robotics` are not installed (the
  recorder needs only Polymetis, libfranka, and the configs);
- a one-line `_version.py` patch: upstream derives `polymetis.__version__`
  from `git describe --tags`, which fails in a tag-less shallow clone and
  breaks `import polymetis`. The static value is only used for the
  client/server metadata equality check, so it is safe here.

Rebuild (only after editing `docker/config/` or the Dockerfile):

```bash
cd /home/andy/polymetis-reference/docker
grep robot_ip config/franka_hardware.yaml          # must be 172.16.0.2
docker build -t droid_reference -f Dockerfile.reference .
docker image inspect droid_reference >/dev/null && echo "reference image OK"
```

Expected: all 12 layers succeed; the conda environment is ~250 packages and
takes most of the time. Observed on `bb8` 2026-12-03: **560 s total**.

**Known build failure.** DROID's own `.docker/nuc/Dockerfile.nuc_panda`
downloads `Miniconda3-latest` and fails with
`Installer requires GLIBC >=2.28, but system has 2.27.` The prebuilt
`ghcr.io/droid-dataset/droid_nuc:panda` image is not publicly pullable, so
this repository's Dockerfile is the supported path. If you ever need to fall
back to DROID's recipe instead, pin the installer:

```bash
cd /home/andy/droid
sed -i 's|Miniconda3-latest-Linux-x86_64.sh|Miniconda3-py310_23.11.0-2-Linux-x86_64.sh|g' \
    .docker/nuc/Dockerfile.nuc_panda
docker build -t droid_nuc_panda -f .docker/nuc/Dockerfile.nuc_panda .
```

That recipe additionally installs DROID's application and `dm_robotics`
layers, which this session does not need and which may have rotted on PyPI.

---

## 3. Dev-machine dry run (no robot) — already reproduced [V]

On the Mac (or any machine with `uv`), inside the toolkit root:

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
summary.

Note: the container image does **not** install the recorder; it runs from the
mounted `/work` directory with the container's Python (`numpy` is already in
the conda env).

---

## 4. Start a container and check it (no arm motion yet) [V]

`/work` is the toolkit directory bind-mounted from the host, so recordings
land directly in `/home/andy/polymetis-reference/reference_recordings`.

```bash
docker run -it --rm --name droid_ref \
  --privileged --network=host --cap-add=SYS_NICE \
  --ulimit rtprio=99 --ulimit memlock=102400 \
  -v /dev:/dev \
  -v /home/andy/polymetis-reference:/work \
  droid_reference
```

The image entrypoint is already `/bin/bash`, so do **not** append `bash` to
the command (the earlier `droid_reference bash` form is wrong).

Inside the container:

```bash
source /root/miniconda3/etc/profile.d/conda.sh && conda activate polymetis-local
cd /work
python -m polyref.preflight --env
```

Expected: `python 3.8.x`, `numpy 1.23.x`, `torch 1.13.1`, `polymetis 0.2`.
If `polymetis` says `MISSING` and the line above it is
`fatal: No names found, cannot describe anything`, the `_version.py` patch is
not in the image; see the failure table.
This is a no-arm check; it does not connect to the robot.

Optional wiring smoke against the Polymetis **mock** mode (state stays at
zero; this checks gRPC and the recorder CLI, not motion). In shell 1:

```bash
launch_robot.py robot_client=franka_hardware \
  robot_client.executable_cfg.mock=true
```

In shell 2 (`docker exec -it droid_ref bash`, then activate conda and
`cd /work`):

```bash
python -m polyref.cli --mode hold --no-reset --no-z-check --skip-preflight \
  --ticks 15 --yes --out /tmp/mock_hold
```

Expected: exit 0, `Saved 15 ticks`. Stop shell 1 with Ctrl-C; if
`Port unavailable`, something stale owns 50051:
`pkill -9 -f 'run_server|franka_panda_cl'`.

---

## 5. Arm session (the real thing) [V]

Every session stores its own JSON metadata. Pass
`--notes "payload 1.1 kg; image <digest>; toolkit <git rev>"` to each command
so the Desk load and the software provenance travel inside the recording
(the 2026-12-03 session did not, so that provenance lives in `SESSIONS.md`).

### 5.1 Start Polymetis

Use the same `docker run` command as section 4 (keep the container name
`droid_ref`).

**Shell 1** — start the server + 1 kHz client:

```bash
source /root/miniconda3/etc/profile.d/conda.sh && conda activate polymetis-local
launch_robot.py robot_client=franka_hardware
```

Expected: `Starting server`, then `Starting robot client...`, then quiet.
If it prints `Unable to connect to robot`, the arm is not in FCI mode or
`robot_ip` is wrong. Leave this shell running.

**Shell 2** — preflight:

```bash
docker exec -it droid_ref bash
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

Acceptance: **sag < 0.02 rad**. If larger, the Desk load (1.1 kg on this
station) is wrong or the arm needs gravity calibration; stop and fix that
first. Do not change controller gains to hide it.

### 5.3 `step` — step response

```bash
python -m polyref.cli --mode step \
  --out /work/reference_recordings/poly_step --yes
```

Expected: exit 0, no abort, `error_ticks: 0`, phases start
`step:j1+, step:j1+:return, ...`. Watch the arm: each step should move and
settle without a reflex. Stop if the arm shakes violently or a reflex fires;
the recorder saves whatever it has.

### 5.4 `smooth` — moving target

```bash
python -m polyref.cli --mode smooth --duration 20 \
  --out /work/reference_recordings/poly_smooth --yes
```

Expected: exit 0; `timing.rate_hz` close to 15; no reflex. This is the
closest synthetic analogue of a policy commanding a moving target.

### 5.5 `replay` — optional, only with a DROID action stream

If you do not have a DROID action stream, skip this step. The `q_d` arrays
recorded in 5.2–5.4 are themselves valid replay inputs for the A/B, and the
first A/B run uses those; a real `trajectory.h5` is for the realism end of
the comparison, not for the controller-law check.

You need an action stream file: `.npz` with `joint_velocity` (N,7), or a raw
DROID `trajectory.h5` with `action/joint_velocity`. Copy it to
`/home/andy/polymetis-reference/episodes/` on the host first (it appears at
`/work/episodes/`). Start at half scale:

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

Then exit the container. The arm is left where it is; that is expected.

---

## 6. Collect the data and hand it off

The recordings are under `/work/reference_recordings`, which is the bind
mount, so they are already on the host at
`/home/andy/polymetis-reference/reference_recordings` (no `docker cp`).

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
| `Installer requires GLIBC >=2.28` during a rebuild | `Miniconda3-latest` needs glibc 2.28; bionic has 2.27 | use `docker/Dockerfile.reference` (§2) or pin the installer (§2 fallback) |
| `docker build ... failed to read dockerfile` | image file is named `Dockerfile.reference` | add `-f Dockerfile.reference` |
| `ghcr.io/droid-dataset/droid_nuc` denied / 404 | prebuilt DROID image is not public | build locally (§2) |
| `conda env create` extremely slow | classic solver on a 250-package env | the image pins the libmamba solver; rebuild from `Dockerfile.reference` |
| `PackagesNotFoundError` creating the env | channel or pinned-build drift | capture the full solver message; the linux-64 solve was verified 2026-12-03 (245 packages, glibc 2.27) |
| `pip install -e ./polymetis` fails | PyPI drift (`alephzero`, grpcio) | `conda run -n polymetis-local pip install -e ./polymetis --no-deps` (conda env already has runtime deps) |
| `fatal: No names found, cannot describe anything` then `polymetis MISSING (list index out of range)` | shallow fairo clone has no git tags; `polymetis/_version.py` crashes | rebuild from the current `Dockerfile.reference` (the `_version.py` patch is a late layer), or patch in the running container: `printf '__version__ = "0.2"\n' > /app/fairo/polymetis/polymetis/python/polymetis/_version.py` |
| JSON says `overruns: 1` and `dt_jitter_ms` ≈ 4–5 ms | startup pacing artifact (first two loop intervals), not a missed cycle | ignore; compare steady-state cadence from ticks ≥ 2 (`SESSIONS.md`) |
| `command_ok` false on a few isolated ticks | Polymetis packet-drop heuristic (`tau_J_d` unchanged), not a fault | ignore unless the 5-consecutive streak abort fires; `error_code` stays 0 |
| `could not import torch/polymetis` | conda env not active | `conda activate polymetis-local` |
| `could not connect ... launch_robot.py` | server not running / wrong port | check shell 1; `ss -ltnp \| grep 50051` |
| `Unable to connect to robot` in shell 1 | FCI not active, wrong `robot_ip`, another client holds the arm | Desk: FCI active; check `robot_ip` in `docker/config/franka_hardware.yaml`; stop other clients |
| preflight `controller gains` FAIL | wrong `franka_hardware.yaml` baked into the image | compare with DROID's config at `33ae6a6`; edit `docker/config/` and rebuild |
| preflight `control rate` FAIL | config not DROID's | same as gains |
| preflight `robot state` FAIL (`error_code`) | arm in reflex / user-stop | clear it in Desk (enabling device, acknowledge), re-run |
| preflight `joint range` FAIL | arm parked on a joint limit | move it toward the reset pose in Desk, re-run |
| preflight `controller idle` FAIL | stale policy | Ctrl-C shell 1, restart it |
| `move_to_joint_positions failed` | reset pose unreachable / not in FCI | move closer in Desk; re-run |
| recording aborts with `target step` | replay stream too aggressive | lower `--replay-scale` |
| recording aborts with `flange z` | trajectory goes toward the table | stop; choose a different episode or use synthetic modes |
| recording aborts with `failed command` | packet drops / RT problem | check container flags (`SYS_NICE`, rtprio/memlock); re-run |
| `sag > 0.02 rad` in hold | wrong Desk EE load | fix the load (1.1 kg here); do not touch gains |
| `Port unavailable` | stale server | `pkill -9 -f 'run_server\|franka_panda_cl'` |
| `libfranka: ... preempted` | something else touched the arm | stop other clients; re-run |

---

## 8. Do not

- Do not append `bash` to `docker run ... droid_reference`; the entrypoint
  already is a shell.
- Do not use `Miniconda3-latest` on the bionic base image; it cannot install.
- Do not try to pull `ghcr.io/droid-dataset/droid_nuc`; it is not public.
- Do not run another FCI client while Polymetis owns the arm.
- Do not install modern Polymetis; it does not have the API this recorder
  calls.
- Do not change `--rate`; it must stay 15 Hz.
- Do not skip `hold`; it validates gravity and payload.
- Do not start `replay` at scale 1.0.
- Do not "fix" a hold sag by changing gains; fix the payload/gravity
  configuration.
- Do not run the DROID GUI or data collection at the same time.
