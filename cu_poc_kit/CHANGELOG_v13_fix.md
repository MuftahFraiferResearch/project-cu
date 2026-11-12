# CÚ PoC kit — v13 fix release

Fixes on top of v13. The scenarios, run commands and log format are unchanged.

## 1. Friendly drones no longer raised as threats

Two causes, both fixed in `cu_poc/cu_poc/core/pipeline.py`:

- **Spoofed friendly re-alerting.** During GNSS spoofing, the cyber monitor links the spoofed
  drone's real track to the position-integrity flag (track shown as VERIFY, engagement withheld).
  The link was re-tested on every update with a strict velocity check, so a noisy velocity
  estimate released the track for one update and it was re-raised as a new SUSPECT/THREAT alert.
  The link is now sticky while the flag is active (`CyberMonitor.track_link`), and a track within
  10 m of the friendly's dead-reckoned true position is linked regardless of velocity noise.
- **Captured target re-alerting.** After a capture, the interceptor carrying the netted drone kept
  the hostile's track, which raised new alerts. Captured tracks are now retired
  (`ThreatEngine.captured`, shared with `Coordinator.captured`; wired in `offline_sim.py` and
  `nodes/c2_core.py`) and reported as "Target captured: netted and under friendly control".

Offline results, 10 seeds per scenario:

| Scenario | Friendly false alerts / run, before | after | Captures before / after |
|---|---|---|---|
| CU-1 (two intruders, spoofing, fog, outage) | 4.8 ± 2.7 | 0.1 ± 0.3 | 20/20 / 20/20 |
| CU-2 swarm lite (single intruder) | 0.4 ± 0.5 | 0.0 ± 0.0 | 10/10 / 10/10 |

Detection and confirmed-track times are identical before and after.

## 2. Results are always saved after a trial (`metrics.json` no longer empty)

- `run_trial.sh` stops ROS with a hard kill, which can cut the log's last line in half; that
  made `evaluate.py` crash and the error was hidden (`2>/dev/null`). All log readers
  (`evaluate.py`, `audit_log.py`, `render_twin_video.py`, the story in `run_trial.sh`) now skip a
  cut-off line, and `evaluate.py` warns how many lines were skipped.
- `run_trial.sh`: metrics are written to a temporary file and checked before being saved; on
  failure the error is kept in `metrics_error.log` and printed. Ctrl+C no longer aborts saving.
  Progress is printed as steps [1/4]–[4/4]. An empty log stops with "was PX4 + Gazebo running?".
- `evaluate.py`: a plotting failure can no longer cost the metrics.

## 3. TUS Athlone breach — not changed yet

Needs `scenario_tus_athlone.yaml` (not in the v13 zip). Likely cause: the engagement safety gate
holding fire because the target is over buildings (debris footprint), which is the gate working
correctly. Check with:

    cd ~/cu_poc_kit/cu_poc && python3 -m cu_poc.offline_sim --scenario config/scenario_tus_athlone.yaml --out ../runs/tus_check >/dev/null
    grep -E '"safety_hold"|"safety_clear"|"breach"' ../runs/tus_check/log.jsonl | head

## Verification

- Unit tests: 44 passed.
- Regression on the other scenarios (2 seeds each, original vs fixed): see `REGRESSION.md`.
