# Session records

Each entry documents one hardware capture of the reference controller. The
raw recordings are git-ignored (`reference_recordings/`); the checksums below
let the A/B prove it used the same files. Hydra launch provenance is tracked
under `outputs/`.

---

## 2026-12-03 — reference session 1 (`bb8`, DROID Panda)

**Result: PASS.** `hold`, `step`, and `smooth` completed with no aborts and no
robot errors. `replay` (RUNBOOK §5.5) was skipped: no DROID action stream was
available. The three recorded `q_d` sequences are themselves valid replay
inputs for the later A/B.

### Provenance

| what | value |
|---|---|
| station | `bb8`, Franka Panda in FCI mode, FCI address `172.16.0.2` |
| DROID recipe commit | `33ae6a6` (configs vendored from it) |
| fairo / Polymetis commit | `0a01a7f` (image) |
| image | `droid_reference`, built from `docker/Dockerfile.reference` on 2026-12-03 (560 s); `_version.py` patch applied in the running container |
| environment | `polymetis-local`: Python 3.8.0, numpy 1.23.5, torch 1.13.1 |
| controller | Polymetis `HybridJointImpedanceControl`; Kq/Kqd/Kx/Kxd = DROID's; `hz: 1000`, `use_real_time: true`, `limit_rate: true`, `lpf_cutoff_frequency: 100` |
| Desk end-effector load | **mass 1.1 kg**, CoM `[0, 0, 0.057]` m, inertia `diag(0.0028, 0.0031, 0.0006)` kg·m², identity flange transform, collision model `None` (DROID's 0.9 kg Robotiq config plus the wrist ZED-mini + mount) |
| toolkit | `polymetis-reference` at the commit that was on `main` during the session (`tool_version: 1.0.0`); the exact toolkit git hash is **not** in the recording metadata (see follow-ups) |

### Preflight

All six checks PASS in all three sessions; reset distance from `RESET_JOINTS`
was 0.03–0.04 rad. The arm was already at the DROID reset pose.

### Artifacts

| file | ticks | duration | sha256 |
|---|---|---|---|
| `archive/m2-small/reference_recordings/poly_hold.npz` | 150 | 9.87 s | `52806c69f8106486d6ad24145435e3d0d29ee7d72a1820ab79efa158aff790d4` |
| `archive/m2-small/reference_recordings/poly_step.npz` | 200 | 13.20 s | `af95122d4dd46de49d7cfe078e1a8a405c9c2aa11e72bac54bca3b0d58445353` |
| `archive/m2-small/reference_recordings/poly_smooth.npz` | 300 | 19.87 s | `e37edfeef892f5b54df4bc9e6a4aa410b8f507afac3b4e59725ef54389145985` |
| `archive/m2-small/reference_recordings/poly_hold.json` | — | — | `d4080a4e67c44895a03b1561f917fdbae810148a0dafb9b16f9e031b7a89a198` |
| `archive/m2-small/reference_recordings/poly_step.json` | — | — | `afe2ba4ef55aaf71a078635d86d1f7dae74a8504dbdd84147d5e3f5facfbf968` |
| `archive/m2-small/reference_recordings/poly_smooth.json` | — | — | `057f2c7c4170c673116139b47874ae288da285ff85005cb5f64f48aa2fc7c604` |

Launch provenance: `archive/m2-small/outputs/2026-12-03/23-20-37/` (real session);
`archive/m2-small/outputs/2026-12-03/23-19-35/` is the mock-mode smoke launch.

### Results

| mode | ticks | rate | cadence (steady) | max \|τ_computed\| | tracking |
|---|---|---|---|---|---|
| `hold` | 150 | 15.001 Hz | median 66.66 ms, std 0.29 ms, max 67.03 ms | 0.12 Nm | sag **0.0003 rad** over 10 s |
| `step` | 200 | 15.000 Hz | median 66.67 ms, std 0.26 ms, max 66.90 ms | 3.74 Nm (j2) | final error 0.002–0.026 rad per joint |
| `smooth` | 300 | 15.000 Hz | median 66.67 ms, std 0.21 ms, max 67.12 ms | 1.42 Nm (j2) | RMSE 0.009–0.027 rad; max 0.045 rad |

Other checks, all across the three recordings:

- All arrays finite; `v_action` exactly equals `clip((q_d − q)/0.2, −1, 1)`.
- Start pose within 0.03 rad of `RESET_JOINTS`; step targets exactly ±0.05 rad
  on j1, j2, j4, j5, j6, j7; smooth amplitude 0.05–0.08 rad at 0.05–0.15 Hz.
- Max joint speed 0.373 rad/s (limits 2.075/2.51 rad/s); max torque 3.74 Nm
  (limits 86/11.5 Nm). No saturation.
- Safety layer active but minor: `|τ_safened − τ_computed| ≤ 0.13 Nm`.
- `error_code` 0 everywhere; no aborts; `warnings` empty; `notes` empty.
- Residual external torque in `hold` ≤ 0.3 Nm (no contact); gravity torques
  measured j2 ≈ −11.5 Nm, j4 ≈ +24.1 Nm — consistent with the 1.1 kg load.

### Data-quality notes (read before comparing)

1. **Startup timing artifact.** The first two loop intervals are 3 ms and
   63 ms, then the cadence settles at 66.66 ms. This is why every JSON says
   `overruns: 1` (the tick-0 pacing deadline) and why `timing.dt_jitter_ms`
   is 3.7–5.2 ms even though the steady-state std is 0.21–0.29 ms. The
   `overruns: 1` is **not** a missed control cycle. The A/B must compute
   cadence from ticks ≥ 2 (or compare medians/p95), and should not compare
   the JSON `dt_jitter_ms` field directly.
2. **`command_ok=False` on a few isolated ticks** (5 / 3 / 5 per session).
   Polymetis sets `prev_command_successful` by checking whether `tau_J_d`
   changed since the previous 1 kHz cycle; when a target is static the
   desired torque can be bit-identical, so the heuristic reports "not
   successful" even though the command was applied. All failures were
   isolated (max streak 1, abort threshold is 5 consecutive), `error_code`
   stayed 0. Not a fault.
3. **Row alignment.** `q[t]` is read at the start of tick `t`, before the
   target `q_d[t]` is sent, so `q` and `q_d` in the same row are not
   simultaneous (the JSON `alignment_note` describes the analogous shift for
   torques). Cross-stack comparisons are fair because both sides are
   recorded the same way; absolute "tracking error" values carry that
   inherent ~1-tick bias.
4. Expected warnings in the logs, not faults: the `libtorchscript_pinocchio`
   / `libtorchrot` "loading from default build directory" warnings (the
   build leaves the `.so` files in `build/torch_isolation/`), the Hydra
   "Missing @package directive" warning, and the `pkg_resources`
   deprecation warning.

### Follow-ups

- Next session: pass `--notes` (e.g. `--notes "payload 1.1 kg; image
  droid_reference@<digest>; toolkit <git rev>"`) so payload and image
  provenance are inside the recording itself.
- The recorder does not record which image digest or toolkit git revision
  produced a capture; adding that to the JSON metadata is a small, worthwhile
  change before the A/B.
- A real DROID `trajectory.h5` (or a π0.5 action stream) is still needed for
  the realism end of the A/B; the synthetic streams cover the controller-law
  comparison in the meantime.

---

## 2026-12-04 — reference session 2 (M2B large amplitude)

**Result: PASS capture.** `large_step` and `large_smooth`, each recorded twice,
completed with no aborts, no robot errors, and no late command streaks. The
neodroid A/B that used these streams is a separate result; see
`../../neodroid/docs/m2.md`.

### Captures

| file | ticks | start error | sha256 |
|---|---:|---:|---|
| `archive/m2b/reference_recordings/poly_large_step_r1.npz` | 298 | 0.0222 rad | `bc6ca551f06c97a861bab0b0b1531e83052b8a71f8aaa3c96a01b40b0bb19bef` |
| `archive/m2b/reference_recordings/poly_large_step_r2.npz` | 298 | 0.0246 rad | `a3f63b7332ed4bfa773b8215b36d5402100ecde377a3f4ab4cc55d0a80610d3f` |
| `archive/m2b/reference_recordings/poly_large_smooth_r1.npz` | 450 | 0.0244 rad | `3b625b7789c1b33e96b79a8e9d655c6e491feface8085077bcb4605ffdc8eb79` |
| `archive/m2b/reference_recordings/poly_large_smooth_r2.npz` | 450 | 0.0168 rad | `4618910d8838c8011499db4027163dfb4fd8c8f9b2bbcb69b63dc17bc9896b28` |

Streams: `large_step` = 0.20 rad steps, 12 ticks held, 10 settle; `large_smooth`
= 4× amplitude, 2× frequency, seed 7, 30 s. Both started from
`config/m2b_start_pose.json`; the actual position-reset residuals are the
`start_error` column above. Preflight passed in all four runs; `error_ticks` was
0. Logs and checksums are in `archive/m2b/reference_recordings/logs_and_sha256sum.txt`.
