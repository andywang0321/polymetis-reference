# neodroid A/B report

- reference: `unknown` (mode=smooth, 300 ticks)
- replacement: `unknown` (mode=replay-neodroid)
- window: first 100 ticks (torque/law)
- skip: first 2 ticks dropped from divergence, target, steady timing, and verdict

## Verdict

**FAIL (3 of 6 checks failed)**

| check | value | threshold | status |
|---|---|---|---|
| max_abs_q_rad | 0.032483 | 0.02 | FAIL |
| rms_q_rad | 0.012831 | 0.005 | FAIL |
| max_abs_qd_rad | 0.033876 | 0.02 | FAIL |
| rate_tolerance_hz | 0.005156 | 0.2 | PASS |
| max_late_actions | 0 | 0 | PASS |
| require_no_abort | True | True | PASS |

## 1. Loop timing

**Raw (all ticks)**

| metric | reference | replacement |
|---|---|---|
| rate_hz | 15.0002 | 14.9939 |
| dt_median_ms | 66.6658 | 66.6940 |
| dt_p95_ms | 66.7621 | 67.8609 |
| dt_max_ms | 67.1158 | 303.6483 |
| dt_jitter_ms | 3.6810 | 13.7038 |

**Steady (ticks >= 2)**

| metric | reference | replacement |
|---|---|---|
| n_ticks | 298.0000 | 298.0000 |
| rate_hz | 15.0000 | 14.9948 |
| dt_median_ms | 66.6665 | 66.6896 |
| dt_p95_ms | 66.7622 | 67.8407 |
| dt_max_ms | 67.1158 | 70.4755 |
| dt_jitter_ms | 0.0649 | 0.7727 |

## 2. Target stream

- max |q_d_ref - q_d_new|: **3.39e-02 rad**
- identical streams: False

## 3. Trajectory divergence

- overall RMS: **0.0128 rad**; max 0.0325 rad; worst joint 6
- per-joint RMS: [0.002997, 0.00996, 0.003383, 0.020574, 0.00805, 0.020831, 0.010529]
- first tick with max diff > 0.005 rad: 2
- first tick with max diff > 0.01 rad: 2
- first tick with max diff > 0.02 rad: 29
- first tick with max diff > 0.05 rad: None
- first tick with max diff > 0.1 rad: None

## 4. Torque agreement

_not available (a recording lacks `tau_computed`)_

## 6. Warnings and aborts

