# neodroid A/B report

- reference: `unknown` (mode=hold, 150 ticks)
- replacement: `unknown` (mode=replay-neodroid)
- window: first 100 ticks (torque/law)
- skip: first 2 ticks dropped from divergence, target, steady timing, and verdict

## Verdict

**FAIL (3 of 6 checks failed)**

| check | value | threshold | status |
|---|---|---|---|
| max_abs_q_rad | 0.029781 | 0.02 | FAIL |
| rms_q_rad | 0.019498 | 0.005 | FAIL |
| max_abs_qd_rad | 0.02978 | 0.02 | FAIL |
| rate_tolerance_hz | 0.006491 | 0.2 | PASS |
| max_late_actions | 0 | 0 | PASS |
| require_no_abort | True | True | PASS |

## 1. Loop timing

**Raw (all ticks)**

| metric | reference | replacement |
|---|---|---|
| rate_hz | 15.0014 | 14.9935 |
| dt_median_ms | 66.6605 | 66.6955 |
| dt_p95_ms | 66.8271 | 68.3896 |
| dt_max_ms | 67.0314 | 205.3357 |
| dt_jitter_ms | 5.1951 | 11.3740 |

**Steady (ticks >= 2)**

| metric | reference | replacement |
|---|---|---|
| n_ticks | 148.0000 | 148.0000 |
| rate_hz | 15.0011 | 14.9935 |
| dt_median_ms | 66.6616 | 66.6955 |
| dt_p95_ms | 66.8278 | 68.3589 |
| dt_max_ms | 67.0314 | 70.9624 |
| dt_jitter_ms | 0.0941 | 1.0540 |

## 2. Target stream

- max |q_d_ref - q_d_new|: **2.98e-02 rad**
- identical streams: False

## 3. Trajectory divergence

- overall RMS: **0.0195 rad**; max 0.0298 rad; worst joint 7
- per-joint RMS: [0.01404, 0.021988, 0.000769, 0.021881, 0.017949, 0.017113, 0.02977]
- first tick with max diff > 0.005 rad: 2
- first tick with max diff > 0.01 rad: 2
- first tick with max diff > 0.02 rad: 2
- first tick with max diff > 0.05 rad: None
- first tick with max diff > 0.1 rad: None

## 4. Torque agreement

_not available (a recording lacks `tau_computed`)_

## 6. Warnings and aborts

