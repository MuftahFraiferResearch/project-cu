"""Engagement audit log (accountability): every decision, safety-gate hold, report and recovery.
Usage: python eval/audit_log.py <run>/log.jsonl <scenario.yaml> > engagement_log.md"""
import json, sys, yaml

log, scen = sys.argv[1], sys.argv[2]
cfg = yaml.safe_load(open(scen))
sf = cfg.get("safety") or {}
rows = []
for line in open(log):
    try:
        r = json.loads(line)
    except ValueError:      # line cut off when the run was stopped
        continue
    t, d = r["t"], r["data"]
    if r["topic"] == "decisions":
        kind = d.get("decision", "AUTHORISE")
        what = {"AUTHORISE": "Engagement authorised", "AUTHORISE_DIVERT": "Divert authorised",
                "REPORT": f"Reported to {d.get('to', 'the authorities')} (simulated) - no engagement authority"}.get(kind, kind)
        rows.append((t, what, f"track {d.get('track')}", d.get("by", "")))
    elif r["topic"] == "events" and d.get("type") in ("safety_hold", "safety_clear", "target_recovered", "diverted",
                                                       "net_miss", "mission_complete"):
        txt = {"safety_hold": f"Safety gate HOLD: {d.get('reason')}", "safety_clear": "Safety gate clear",
               "target_recovered": f"Captured drone delivered to the recovery area {d.get('at')}",
               "diverted": f"{d.get('target')} diverted (turned away)", "net_miss": f"Net missed {d.get('target')}",
               "mission_complete": "Mission complete"}[d["type"]]
        rows.append((t, txt, f"track {d.get('track', '-')}", "system"))
    elif r["topic"] == "capture":
        rows.append((t, f"CAPTURE of {d.get('target')}", f"track {d.get('track')}", d.get("by", "")))
    elif r["topic"] == "breach":
        rows.append((t, f"BREACH by {d.get('target')}", "-", "-"))
print(f"# Engagement audit log - {cfg['name']}\n")
print(f"- Development stage: **{sf.get('stage', 'SITL')}**")
print(f"- Engagement authority: **{sf.get('authority', 'simulation').replace('_', ' ')}**")
if sf.get("trial_area"):
    print(f"- Controlled trial area: radius {sf['trial_area']['radius']:.0f} m around the protected asset")
print(f"- Safety gate: building buffer {sf.get('building_buffer_m', '-')} m, friendly separation "
      f"{sf.get('min_friendly_sep_m', '-')} m, minimum visibility {sf.get('min_visibility_m', '-')} m")
print("- Every engagement requires human authorisation (here: the auto-operator stand-in for repeatable runs)\n")
print("| Mission time (s) | Event | Track | By |\n|---|---|---|---|")
for t, what, trk, by in rows:
    print(f"| {t:.1f} | {what} | {trk} | {by} |")
