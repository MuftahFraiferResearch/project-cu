"""Compute proof-of-concept metrics for RQ1, RQ3 and RQ4 from a run log.

Usage: python eval/evaluate.py runs/offline/log.jsonl [--plots]
Works for both the offline simulator and the ROS 2 logger (same JSONL format).
"""
import argparse
import bisect
import json
import os
from collections import defaultdict
import numpy as np


def load(path):
    """Read a run log. Lines cut off when a run is stopped (logger killed mid-write) are
    skipped with a warning instead of failing the whole evaluation."""
    by = defaultdict(list)
    bad = 0
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
                by[r["topic"]].append((r["t"], r["data"]))
            except (ValueError, KeyError, TypeError):
                bad += 1
    if bad:
        import sys
        print(f"warning: skipped {bad} malformed log line(s) in {path}", file=sys.stderr)
    return by


def gt_at(gt, times, t):
    i = bisect.bisect_left(times, t)
    i = min(max(i, 0), len(gt) - 1)
    if i > 0 and abs(times[i - 1] - t) < abs(times[i] - t):
        i -= 1
    return gt[i][1]


def match(track_pos, objs, gate=30.0):
    best = None
    for o in objs:
        d = float(np.linalg.norm(np.asarray(o["pos"]) - np.asarray(track_pos)))
        if d < gate and (best is None or d < best[0]):
            best = (d, o)
    return best


def evaluate(path, plots=False):
    L = load(path)
    gt = L["gt"]
    gtt = [t for t, _ in gt]
    roles = {}
    for _, objs in gt:
        for o in objs:
            roles[o["id"]] = o.get("role", "bird")
    hostiles = sorted(k for k, v in roles.items() if v == "hostile")
    cap_time_early = {c["target"]: t for t, c in L["capture"]}
    R = {"RQ0": {}, "RQ1": {}, "RQ3": {}, "RQ4": {}, "CYBER": {}}

    # ------------------------------------------------ RQ1 detection / localisation / tracking
    first_det = {}
    for t, truth in L["truth_dets"]:
        for d in truth:
            first_det.setdefault(d["truth"], t)
    err = defaultdict(list)
    ids = defaultdict(list)
    first_track = {}
    votes = defaultdict(lambda: defaultdict(int))
    tmatch = {}
    for t, tracks in L["tracks"]:
        objs = gt_at(gt, gtt, t)
        for tr in tracks:
            m = match(tr["pos"], objs)
            if m is None:
                continue
            d, o = m
            err[o["id"]].append(d)
            ids[o["id"]].append(tr["id"])
            first_track.setdefault(o["id"], t)
            votes[tr["id"]][o["id"]] += 1
            tmatch[(round(t, 3), tr["id"])] = o["id"]
    track_obj = {tid: max(v, key=v.get) for tid, v in votes.items()}    # majority match per track
    for h in hostiles:
        seq = ids.get(h, [])
        switches = sum(1 for a, b in zip(seq, seq[1:]) if a != b)
        start = next((d["t"] for _, d in L["events"] if False), None)
        R["RQ1"][h] = {
            "first_detection_s": first_det.get(h),
            "first_confirmed_track_s": first_track.get(h),
            "loc_rmse_m": round(float(np.sqrt(np.mean(np.square(err[h])))), 2) if err.get(h) else None,
            "loc_p90_m": round(float(np.percentile(err[h], 90)), 2) if err.get(h) else None,
            "id_switches": switches,
        }
    # fog effect on localisation error (all drones)
    fog = [(t, e) for t, e in L["events"] if e.get("type") == "weather"]
    if fog:
        t_fog = fog[0][0]
        t_clear = fog[1][0] if len(fog) > 1 else 1e9
        pre, during = [], []
        for t, tracks in L["tracks"]:
            objs = gt_at(gt, gtt, t)
            for tr in tracks:
                m = match(tr["pos"], objs)
                if m and roles.get(m[1]["id"]) in ("hostile", "benign"):
                    (during if t_fog <= t < t_clear else pre).append(m[0])
        R["RQ1"]["loc_rmse_clear_vs_fog_m"] = [round(float(np.sqrt(np.mean(np.square(x)))), 2) if x else None
                                               for x in (pre, during)]
    conflicts = [f["conflict"] for _, fu in L["fused"] for f in fu.values()]
    R["RQ1"]["mean_cross_region_conflict"] = round(float(np.mean(conflicts)), 3) if conflicts else None

    # ------------------------------------------------ RQ3 decision support / HITL
    by_track = defaultdict(list)
    for (tt, tid_), o in tmatch.items():
        by_track[tid_].append((tt, o))

    def obj_at(t, tid):
        """Object matched to track tid at time t (nearest tracking update within 1 s)."""
        o = tmatch.get((round(t, 3), tid))
        if o is not None or tid not in by_track:
            return o
        tt, o = min(by_track[tid], key=lambda x: abs(x[0] - t))
        return o if abs(tt - t) <= 1.0 else None
    alerts = [a for _, a in L["alerts"]]
    for a in alerts:
        a["_obj"] = obj_at(a["t"], a["track"])
    false_alerts = [a for a in alerts if roles.get(a["_obj"], "unmatched") != "hostile"]
    first_alert, verify_first = {}, {}
    for t, ths in L["threats"]:
        for th in ths:
            o = obj_at(t, th["track"])
            if o in hostiles:
                if th["level"] in ("SUSPECT", "THREAT"):
                    first_alert.setdefault(o, t)
                if th["level"] == "VERIFY":
                    verify_first.setdefault(o, t)
    sortie = {}
    for t, a in L["assignments"]:
        for agent, task in a.items():
            if task.startswith("observe:"):
                o = track_obj.get(int(task.split(":")[1]))
                if o in hostiles and o not in sortie:
                    sortie[o] = {"t": t, "agent": agent}
    decisions = [d for _, d in L["decisions"] if d.get("decision", "AUTHORISE") == "AUTHORISE"]
    diverts = [d for _, d in L["decisions"] if d.get("decision") == "AUTHORISE_DIVERT"]
    R["RQ3"] = {
        "alerts_total": len(alerts),
        "false_alerts (benign/friendly/bird/unmatched)": len(false_alerts),
        "first_alert_s": first_alert,
        "first_verify_request_s": verify_first,
        "first_verification_sortie": sortie,
        "false_alert_breakdown": dict(__import__("collections").Counter(
            str(a["_obj"]) for a in false_alerts)),
        "operator_decisions": [{"track": d["track"], "target": obj_at(d["requested"], d["track"]),
                                "requested_s": d["requested"], "authorised_s": d["t"],
                                "decision_latency_s": round(d["t"] - d["requested"], 1)} for d in decisions],
        "alerts_with_evidence": sum(1 for a in alerts if a.get("evidence")),
    }

    # ------------------------------------------------ RQ4 coordination / network / engagement
    asg = L["assignments"]
    changes, prev = 0, {}
    for _, a in asg:
        for k, v in a.items():
            if prev.get(k) != v:
                changes += 1
        prev = a
    observe_by = defaultdict(set)
    for _, a in asg:
        for agent, task in a.items():
            if task.startswith("observe:"):
                observe_by[agent].add(task)
    net = [d for _, d in L["net"]]
    by_slice = defaultdict(lambda: {"sent": 0, "dropped": 0, "lat": []})
    for d in net:
        s = by_slice[d["slice"]]
        s["sent"] += 1
        if d["delay"] is None:
            s["dropped"] += 1
        else:
            s["lat"].append(d["delay"] * 1000)
    mesh_time = sum(1 for _, st in L["net_status"] for v in st.values() if v == "mesh") * 0.5
    captures = [d for _, d in L["capture"]]
    breaches = [d for _, d in L["breach"]]
    cap_time = {c["target"]: t for t, c in L["capture"]}
    R["RQ4"] = {
        "assignment_changes": changes,
        "agents_used_for_observation": {k: len(v) for k, v in observe_by.items()},
        "network": {k: {"sent": v["sent"], "loss_pct": round(100 * v["dropped"] / max(v["sent"], 1), 2),
                        "mean_latency_ms": round(float(np.mean(v["lat"])), 1) if v["lat"] else None,
                        "p95_latency_ms": round(float(np.percentile(v["lat"], 95)), 1) if v["lat"] else None}
                    for k, v in by_slice.items()},
        "mesh_fallback_agent_seconds": mesh_time,
        "captures": {c["target"]: cap_time[c["target"]] for c in captures},
        "breaches": [b["target"] for b in breaches],
        "diverted": [e["target"] for _, e in L["events"] if e.get("type") == "diverted"],
        "divert_authorisations": len(diverts),
    }
    for h in hostiles:
        if h in cap_time and h in first_det:
            R["RQ4"].setdefault("detect_to_capture_s", {})[h] = round(cap_time[h] - first_det[h], 1)

    # ------------------------------------------------ RQ0 unified detection (swarm + fixed)
    rq0 = {}
    for h in hostiles:
        def asset_dist_at(t):
            o = next((o for o in gt_at(gt, gtt, t) if o["id"] == h), None)
            return None if o is None else round(float(np.hypot(o["pos"][0], o["pos"][1])), 1)
        ft = first_track.get(h)
        fa = first_alert.get(h)
        auth = next((d for d in decisions if obj_at(d["requested"], d["track"]) == h
                     or track_obj.get(d["track"]) == h), None)
        # track coverage: share of time the hostile is within 1000 m and covered by a matched track
        inside, covered = 0, 0
        tracked_times = {round(t, 3) for (t, tid), o in tmatch.items() if o == h}
        for t, _ in L["tracks"]:
            d = asset_dist_at(t)
            if d is not None and d < 1000 and not (h in cap_time_early and t > cap_time_early[h]):
                inside += 1
                covered += round(t, 3) in tracked_times
        wx = [(t, e) for t, e in L["events"] if e.get("type") == "weather"]
        fog_w = [(t, wx[i + 1][0] if i + 1 < len(wx) else 1e9)
                 for i, (t, e) in enumerate(wx) if e.get("visibility_m", 1e9) < 1000]
        out_w = [(t, t + float(e.get("duration", 0))) for t, e in L["events"] if e.get("type") == "outage"]
        def cov_in(wins):
            ins, cov = 0, 0
            for t, _ in L["tracks"]:
                if not any(a <= t < b for a, b in wins): continue
                d = asset_dist_at(t)
                if d is not None and d < 1000 and not (h in cap_time_early and t > cap_time_early[h]):
                    ins += 1; cov += round(t, 3) in tracked_times
            return round(100.0 * cov / ins, 1) if ins else None
        rq0[h] = {
            "first_detection_dist_m": asset_dist_at(first_det[h]) if h in first_det else None,
            "first_track_dist_m": asset_dist_at(ft) if ft else None,
            "first_alert_dist_m": asset_dist_at(fa) if fa else None,
            "authorised_dist_m": asset_dist_at(auth["t"]) if auth else None,
            "track_coverage_pct": round(100.0 * covered / inside, 1) if inside else None,
            "fog_coverage_pct": cov_in(fog_w),
            "outage_coverage_pct": cov_in(out_w),
        }
    R["RQ0"] = rq0

    # ------------------------------------------------ cyber
    fl = defaultdict(lambda: None)
    for t, flags in L["cyber"]:
        for f in flags:
            key = f"{f['kind']}:{f['subject']}"
            if fl[key] is None:
                fl[key] = t
    ev = {e["type"]: t for t, e in L["events"]}
    R["CYBER"] = {
        "first_flags_s": dict(fl),
        "gnss_spoof_start_s": ev.get("gnss_spoof"),
        "fake_injection_start_s": ev.get("fake_detections"),
        "tampered_messages_rejected": len(L["cyber_auth"]),
    }

    if plots:
        try:                                 # a plotting problem must never cost the metrics
            _plots(L, gt, gtt, hostiles, tmatch, os.path.dirname(path))
        except Exception as e:
            import sys
            print(f"warning: plots skipped ({e})", file=sys.stderr)
    return R


def _plots(L, gt, gtt, hostiles, tmatch, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 7))
    paths = defaultdict(list)
    for _, objs in gt:
        for o in objs:
            if not o["id"].startswith("bird"):
                paths[o["id"]].append(o["pos"])
    for k, p in paths.items():
        p = np.asarray(p)
        ax.plot(p[:, 0], p[:, 1], lw=1, label=f"GT {k}")
    tp = defaultdict(list)
    for _, tracks in L["tracks"]:
        for tr in tracks:
            tp[tr["id"]].append(tr["pos"])
    for tid, p in tp.items():
        p = np.asarray(p)
        ax.plot(p[:, 0], p[:, 1], ".", ms=1.5, alpha=0.5)
    for r, c in ((150, "r"), (450, "orange")):
        ax.add_patch(plt.Circle((0, 0), r, fill=False, ls="--", color=c))
    ax.set_aspect("equal")
    ax.set_xlabel("East (m)")
    ax.set_ylabel("North (m)")
    ax.legend(fontsize=6, loc="lower left")
    ax.set_title("Ground truth (lines) vs fused tracks (dots)")
    fig.savefig(os.path.join(out, "tracks.png"), dpi=200, bbox_inches="tight")

    fig, ax = plt.subplots(figsize=(8, 3))
    lv = {"NONE": 0, "MONITOR": 1, "VERIFY": 2, "SUSPECT": 3, "THREAT": 4}
    series = defaultdict(list)
    for t, ths in L["threats"]:
        for th in ths:
            o = tmatch.get((round(t, 3), th["track"]))
            if o in hostiles:
                series[o].append((t, lv[th["level"]]))
    for o, s in series.items():
        s = np.asarray(s)
        ax.step(s[:, 0], s[:, 1], where="post", label=o)
    for t, e in L["events"]:
        if e.get("type") not in ("rtl", "terminal_lock"):
            ax.axvline(t, color="grey", lw=0.5)
            ax.text(t, 4.15, e["type"].replace("_", " "), rotation=90, fontsize=5, va="bottom", color="grey")
    for t, c in L["capture"]:
        ax.plot(t, 4, "k*", ms=8)
        ax.annotate(f"capture {c['target']}", (t, 4), xytext=(3, -12), textcoords="offset points", fontsize=6)
    ax.set_yticks(list(lv.values()), list(lv.keys()))
    ax.set_xlabel("Time (s)")
    ax.legend(fontsize=7)
    ax.set_ylim(-0.3, 5.2)
    ax.set_title("Threat level of hostile tracks (grey lines = scripted events)", pad=18)
    fig.savefig(os.path.join(out, "threat_levels.png"), dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--plots", action="store_true")
    a = ap.parse_args()
    print(json.dumps(evaluate(a.log, a.plots), indent=2, default=str))
