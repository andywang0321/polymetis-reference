# neodroid A/B report

- reference: `unknown` (mode=step, 200 ticks)
- replacement: `unknown` (mode=replay-neodroid)
- window: first 100 ticks (torque/law)
- skip: first 2 ticks dropped from divergence, target, steady timing, and verdict

## Verdict

**FAIL (3 of 6 checks failed)**

| check | value | threshold | status |
|---|---|---|---|
| max_abs_q_rad | 0.041763 | 0.02 | FAIL |
| rms_q_rad | 0.020755 | 0.005 | FAIL |
| max_abs_qd_rad | 0.032777 | 0.02 | FAIL |
| rate_tolerance_hz | 0.012242 | 0.2 | PASS |
| max_late_actions | 0 | 0 | PASS |
| require_no_abort | True | True | PASS |

## 1. Loop timing

**Raw (all ticks)**

| metric | reference | replacement |
|---|---|---|
| rate_hz | 15.0003 | 14.9876 |
| dt_median_ms | 66.6653 | 66.7217 |
| dt_p95_ms | 66.7398 | 68.0117 |
| dt_max_ms | 66.8981 | 676.5717 |
| dt_jitter_ms | 4.5062 | 43.1411 |

**Steady (ticks >= 2)**

| metric | reference | replacement |
|---|---|---|
| n_ticks | 198.0000 | 198.0000 |
| rate_hz | 15.0001 | 14.9878 |
| dt_median_ms | 66.6661 | 66.7211 |
| dt_p95_ms | 66.7400 | 67.9799 |
| dt_max_ms | 66.8981 | 75.0642 |
| dt_jitter_ms | 0.0515 | 1.1570 |

## 2. Target stream

- max |q_d_ref - q_d_new|: **3.28e-02 rad**
- identical streams: False

## 3. Trajectory divergence

- overall RMS: **0.0208 rad**; max 0.0418 rad; worst joint 7
- per-joint RMS: [0.012534, 0.023979, 0.001953, 0.028223, 0.018518, 0.017671, 0.028772]
- first tick with max diff > 0.005 rad: 2
- first tick with max diff > 0.01 rad: 2
- first tick with max diff > 0.02 rad: 2
- first tick with max diff > 0.05 rad: None
- first tick with max diff > 0.1 rad: None

## 4. Torque agreement

_not available (a recording lacks `tau_computed`)_

## 6. Warnings and aborts

