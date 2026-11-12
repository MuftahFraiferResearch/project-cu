#!/usr/bin/env bash
# Run one CU trial end to end and save it automatically when the mission is complete.
#   - starts the CU system (ROS 2 nodes, RViz digital twin with captions)
#   - detects mission completion: every intruder captured, diverted or breached
#   - stops the run, computes metrics + plots, renders the digital-twin video (MP4)
#   - copies everything to  <dest>/<trial>/   (default dest: D:\Cu Project)
#
# Usage (Terminal 3, after rosenv; PX4 + Gazebo already running in Terminal 1):
#   ~/cu_poc_kit/scripts/run_trial.sh <scenario name> <trial name> ["/mnt/d/Cu Project"]
#   e.g. ~/cu_poc_kit/scripts/run_trial.sh scenario_cu2_swarm_payload_lite trial_1
set -uo pipefail
KIT="$(cd "$(dirname "$0")/.." && pwd)"
SCEN_NAME="${1:?scenario name, e.g. scenario_cu2_swarm_payload_lite}"
TRIAL="${2:?trial name, e.g. trial_1}"
DEST="${3:-/mnt/d/Cu Project}"
SCEN="$KIT/cu_poc/config/${SCEN_NAME%.yaml}.yaml"
OUT="$HOME/cu_runs/$TRIAL"
[ -f "$SCEN" ] || { echo "scenario not found: $SCEN"; exit 1; }
command -v ffmpeg >/dev/null || { echo "ffmpeg missing: run  sudo apt install -y ffmpeg  then try again"; exit 1; }
[ -n "${ROS_DISTRO:-}" ] || { echo "ROS not sourced: run  rosenv  first"; exit 1; }
rm -rf "$OUT"; mkdir -p "$OUT"
echo "=== $TRIAL: $SCEN_NAME   (results -> $DEST/$TRIAL)"

setsid ros2 launch cu_poc cu_poc.launch.py scenario_file:="$SCEN" out_dir:="$OUT" demo:=true &
LAUNCH=$!
trap 'kill -INT -$LAUNCH 2>/dev/null; exit 130' INT

# ---- wait until every intruder is resolved (captured / diverted / breached), with a safety timeout
LIMIT=$(python3 -c "import yaml;print(int(yaml.safe_load(open('$SCEN'))['duration'])*3+180)")
START=$(date +%s); DONE_AT=""
while kill -0 $LAUNCH 2>/dev/null; do
  sleep 3
  STATUS=$(python3 - "$OUT/log.jsonl" "$SCEN" << 'PY'
import json, sys, yaml, os
log, scen = sys.argv[1], sys.argv[2]
cfg = yaml.safe_load(open(scen))
hostiles = {n for n, v in cfg["vehicles"].items() if v["role"] == "hostile"}
choreo = bool(cfg.get("choreography"))
done, complete = set(), False
if os.path.exists(log):
    for line in open(log):
        try: r = json.loads(line)
        except Exception: continue
        d = r["data"]
        if r["topic"] in ("capture", "breach"): done.add(d.get("target"))
        if r["topic"] == "events" and d.get("type") == "diverted": done.add(d.get("target"))
        if r["topic"] == "events" and d.get("type") == "mission_complete": complete = True
finished = complete if choreo else (hostiles and hostiles <= done)
print("DONE" if finished else f"{len(done & hostiles)}/{len(hostiles)}")
PY
)
  if [ "$STATUS" = "DONE" ] && [ -z "$DONE_AT" ]; then
    DONE_AT=$(date +%s); echo ">>> mission complete - saving in 5 s"
  fi
  if [ -n "$DONE_AT" ] && [ $(( $(date +%s) - DONE_AT )) -ge 5 ]; then break; fi
  if [ $(( $(date +%s) - START )) -ge $LIMIT ]; then echo ">>> timeout - saving what we have"; break; fi
done
kill -INT -$LAUNCH 2>/dev/null; sleep 4; kill -KILL -$LAUNCH 2>/dev/null
pkill -f "/lib/cu_poc/" 2>/dev/null; pkill -f rviz2 2>/dev/null

# ---- results (Ctrl+C no longer aborts saving: an interrupted save used to leave metrics.json empty)
trap 'echo ">>> still saving results - please wait (Ctrl+C is ignored until saving finishes)"' INT
if [ ! -s "$OUT/log.jsonl" ]; then
  echo "!!! no log recorded ($OUT/log.jsonl is empty) - was PX4 + Gazebo running in Terminal 1?"
  exit 1
fi
echo "=== [1/4] computing metrics ..."
if python3 "$KIT/eval/evaluate.py" "$OUT/log.jsonl" --plots > "$OUT/metrics.json.tmp" 2> "$OUT/metrics_error.log" \
   && python3 -c "import json,sys; json.load(open(sys.argv[1]))" "$OUT/metrics.json.tmp" 2>/dev/null; then
  mv "$OUT/metrics.json.tmp" "$OUT/metrics.json"; rm -f "$OUT/metrics_error.log"
  echo "    metrics saved"
else
  rm -f "$OUT/metrics.json.tmp"
  echo "!!! metrics FAILED - error kept in $OUT/metrics_error.log :"; tail -5 "$OUT/metrics_error.log"
fi
echo "=== [2/4] rendering the digital-twin video (1-3 min) ..."
python3 "$KIT/eval/render_twin_video.py" "$OUT/log.jsonl" "$SCEN" "$OUT/${TRIAL}_digital_twin.mp4" --speed 4 --fps 12 \
  || echo "!!! video rendering failed (metrics are still saved)"
echo "=== [3/4] writing the story and the engagement log ..."
python3 - "$OUT" "$SCEN" "$KIT" << 'PY' > "$OUT/summary.txt"
import json, sys, yaml
sys.path.insert(0, sys.argv[3] + "/cu_poc")
from cu_poc.core.narrator import Narrator
cfg = yaml.safe_load(open(sys.argv[2])); n = Narrator(cfg)
print(cfg["name"]); print("=" * len(cfg["name"]))
for line in open(sys.argv[1] + "/log.jsonl"):
    try: r = json.loads(line)
    except ValueError: continue
    for c in n.feed(r["topic"], r["t"], r["data"]):
        print(f"t={c['t']:6.1f}s  {c['text']}")
PY
python3 "$KIT/eval/audit_log.py" "$OUT/log.jsonl" "$SCEN" > "$OUT/engagement_log.md" 2>/dev/null
echo "=== [4/4] copying to $DEST/$TRIAL ..."
mkdir -p "$DEST/$TRIAL"
cp "$OUT/${TRIAL}_digital_twin.mp4" "$OUT/metrics.json" "$OUT/metrics_error.log" "$OUT/summary.txt" "$OUT/engagement_log.md" "$OUT/log.jsonl" "$DEST/$TRIAL/" 2>/dev/null
cp "$OUT"/*.png "$DEST/$TRIAL/" 2>/dev/null
echo ""
echo "=== SAVED to $DEST/$TRIAL :"
ls -1 "$DEST/$TRIAL"
tail -3 "$OUT/summary.txt"
