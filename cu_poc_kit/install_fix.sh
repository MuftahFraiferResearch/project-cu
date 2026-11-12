#!/usr/bin/env bash
# Install the v13 fix over ~/cu_poc_kit (keeps your TUS Athlone files). Backup: ~/cu_poc_kit_before_fix
set -e
SRC="$(cd "$(dirname "$0")" && pwd)"; DST="$HOME/cu_poc_kit"
FILES="cu_poc/cu_poc/core/pipeline.py cu_poc/cu_poc/offline_sim.py cu_poc/cu_poc/nodes/c2_core.py
eval/evaluate.py eval/audit_log.py eval/render_twin_video.py scripts/run_trial.sh CHANGELOG_v13_fix.md REGRESSION.md"
rm -rf "$HOME/cu_poc_kit_before_fix"; mkdir -p "$HOME/cu_poc_kit_before_fix"
for f in $FILES; do
  [ -f "$DST/$f" ] && { mkdir -p "$HOME/cu_poc_kit_before_fix/$(dirname "$f")"; cp "$DST/$f" "$HOME/cu_poc_kit_before_fix/$f"; }
  mkdir -p "$DST/$(dirname "$f")"; cp "$SRC/$f" "$DST/$f"
done
chmod +x "$DST/scripts/run_trial.sh"
find "$DST" -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true
echo "Installed. Backup of replaced files: ~/cu_poc_kit_before_fix"
echo "If the ROS package is not a symlink install, rebuild:  cd ~/cu_ws && colcon build --symlink-install"
