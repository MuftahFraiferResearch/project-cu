"""Render the CU digital-twin (command-and-control view) as an MP4 video from a mission log.

Shows exactly what the operator's twin shows - status panel, zones, buildings, sensor masts, drones
(role, battery, task, payload), tracks coloured by threat level with trails and predicted paths,
task lines and the narrated captions - with no other windows. Deterministic, no screen capture.

Usage: python eval/render_twin_video.py <run>/log.jsonl <scenario.yaml> <out.mp4> [--speed 4] [--fps 12]
Needs ffmpeg (sudo apt install ffmpeg).
"""
import argparse, json, math, os, shutil, subprocess, sys, tempfile
from collections import defaultdict, deque
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, Wedge

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "cu_poc"))
from cu_poc.core.narrator import Narrator

BG = (0.03, 0.05, 0.09)
LEVEL = {"MONITOR": (0.25, 0.65, 1.0), "VERIFY": (1.0, 0.85, 0.15), "SUSPECT": (1.0, 0.55, 0.05),
         "THREAT": (1.0, 0.15, 0.15), "NONE": (0.55, 0.6, 0.65)}
FRIEND, ICP, CYAN, WHITE, AMBER, RED = (0.2, 1, 0.45), (0.2, 0.9, 1), (0.35, 0.85, 1), (0.95, 0.97, 1), (1, 0.7, 0.15), (1, 0.25, 0.25)
CAP_COL = {"info": WHITE, "warn": AMBER, "alert": RED, "success": (0.35, 0.95, 0.45), "cyber": (0.8, 0.55, 1.0)}


def load(path):
    recs = []
    for l in open(path):
        try:
            recs.append(json.loads(l))
        except ValueError:  # line cut off when the run was stopped
            pass
    recs.sort(key=lambda r: r["t"])
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log"); ap.add_argument("scenario"); ap.add_argument("out")
    ap.add_argument("--speed", type=float, default=4.0, help="video seconds = mission seconds / speed")
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--tail", type=float, default=6.0, help="mission seconds to keep after the result")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.scenario))
    recs = load(a.log)
    if not recs:
        sys.exit("empty log")
    narr = Narrator(cfg)
    z = cfg["zones"]
    ax0, ay0 = z["asset_pos"][:2]
    # extent: everything that matters
    xs = [n["pos"][0] for n in cfg["sensor_nodes"].values()] + [v["spawn"][0] for v in cfg["vehicles"].values()]
    ys = [n["pos"][1] for n in cfg["sensor_nodes"].values()] + [v["spawn"][1] for v in cfg["vehicles"].values()]
    R = max(z["warning_radius"] * 1.25, max(abs(v) for v in xs + ys) * 0.9)
    xlim, ylim = (ax0 - R * 1.55, ax0 + R * 1.25), (ay0 - R * 1.05, ay0 + R * 1.1)

    state = {"tel": {}, "threats": [], "assign": {}, "net": {}, "cyber": [], "auth": False, "divert": False,
             "captured": False, "caps": []}
    trails = defaultdict(lambda: deque(maxlen=60))
    ftrails = defaultdict(lambda: deque(maxlen=30))           # friendly motion trails
    choreo = cfg.get("choreography")
    dt_frame = a.speed / a.fps
    t_end = recs[-1]["t"]
    result_t = None
    frames_dir = tempfile.mkdtemp()
    i, t, k = 0, 0.0, 0
    fig = plt.figure(figsize=(16, 9), dpi=80)
    while t <= t_end + 1e-6:
        while i < len(recs) and recs[i]["t"] <= t:
            r = recs[i]; i += 1
            top, d = r["topic"], r["data"]
            for c in narr.feed(top, r["t"], d):
                state["caps"].append(c)
                done = c["text"].startswith("MISSION COMPLETE") if choreo else c["text"].startswith("RESULT")
                if done and result_t is None:
                    result_t = r["t"]
            if top == "telemetry":
                state["tel"] = d
                for n_, tm_ in d.items():
                    ftrails[n_].append(tm_["pos"][:2])
            elif top == "threats":
                state["threats"] = d
                for th in d:
                    if th["level"] != "NONE":
                        trails[th["track"]].append(th["pos"][:2])
            elif top == "assignments":
                state["assign"] = d
            elif top == "net_status":
                state["net"] = d
            elif top == "cyber":
                state["cyber"] = d
            elif top == "decisions":
                state["auth"] |= d.get("decision") == "AUTHORISE"
                state["divert"] |= d.get("decision") == "AUTHORISE_DIVERT"
            elif top == "capture":
                state["captured"] = True
        state["ftrails"] = ftrails
        draw(fig, cfg, state, trails, t, xlim, ylim)
        fig.savefig(os.path.join(frames_dir, f"f{k:05d}.png"), facecolor=BG)
        k += 1
        if result_t is not None and t > result_t + a.tail:
            break
        t += dt_frame
    plt.close(fig)
    if not shutil.which("ffmpeg"):
        sys.exit(f"ffmpeg not found (sudo apt install ffmpeg); frames are in {frames_dir}")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-framerate", str(a.fps), "-i", os.path.join(frames_dir, "f%05d.png"),
                    "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p", a.out], check=True)
    shutil.rmtree(frames_dir, ignore_errors=True)
    print(f"twin video: {a.out}  ({k} frames, {k / a.fps:.0f} s at {a.speed:g}x)")


def draw(fig, cfg, s, trails, t, xlim, ylim):
    fig.clf()
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_facecolor(BG)
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_aspect("equal"); ax.axis("off")
    for gx in range(int(xlim[0] // 100) * 100, int(xlim[1]) + 100, 100):
        ax.plot([gx, gx], ylim, color=(0.13, 0.17, 0.25), lw=0.5)
    for gy in range(int(ylim[0] // 100) * 100, int(ylim[1]) + 100, 100):
        ax.plot(xlim, [gy, gy], color=(0.13, 0.17, 0.25), lw=0.5)
    z = cfg["zones"]; ax0, ay0 = z["asset_pos"][:2]
    for r, col, lab in ((z["warning_radius"], AMBER, "WARNING"), (z["protected_radius"], RED, "PROTECTED")):
        ax.add_patch(Circle((ax0, ay0), r, color=col, alpha=0.06))
        ax.add_patch(Circle((ax0, ay0), r, fill=False, ec=col, lw=2.2, alpha=0.9))
        ax.text(ax0, ay0 - r - 22, f"{lab} {r:.0f} m", color=col, ha="center", fontsize=10)
    ax.add_patch(Rectangle((ax0 - 20, ay0 - 10), 40, 20, color=RED, alpha=0.9))
    for d in cfg.get("decor", []):                                # roads, pads, trees
        (cx, cy, _) = d["center"]
        if d.get("type") == "cylinder":
            ax.add_patch(Circle((cx, cy), d["radius"] * (1.6 if d["name"].startswith("pad") else 1.0),
                                color=d.get("color", (0.3, 0.3, 0.3)), alpha=0.8))
        else:
            sx, sy = d["size"][:2]
            tr = matplotlib.transforms.Affine2D().rotate_around(cx, cy, d.get("yaw", 0.0)) + ax.transData
            ax.add_patch(Rectangle((cx - sx / 2, cy - sy / 2), sx, sy, color=(0.16, 0.18, 0.22), alpha=0.9, transform=tr))
    sf = cfg.get("safety") or {}
    if sf.get("trial_area"):
        ta = sf["trial_area"]
        ax.add_patch(Circle(ta["center"], ta["radius"], fill=False, ec=(0.6, 0.4, 1.0), lw=1.6, ls="--"))
        ax.text(ta["center"][0], ta["center"][1] + ta["radius"] + 12, "CONTROLLED TRIAL AREA", color=(0.75, 0.6, 1.0),
                ha="center", fontsize=8)
    if sf.get("recovery_area"):
        ra = sf["recovery_area"]
        ax.add_patch(Rectangle((ra[0] - 15, ra[1] - 15), 30, 30, color=(0.6, 0.4, 1.0), alpha=0.45))
        ax.text(ra[0], ra[1] + 22, "RECOVERY AREA", color=(0.75, 0.6, 1.0), ha="center", fontsize=7.5)
    for o in cfg.get("obstacles", []):
        (cx, cy, _), (sx, sy, sz) = o["center"], o["size"]
        col = o.get("color", (0.42, 0.45, 0.52))
        tr = matplotlib.transforms.Affine2D().rotate_around(cx, cy, o.get("yaw", 0.0)) + ax.transData
        ax.add_patch(Rectangle((cx - sx / 2, cy - sy / 2), sx, sy, color=[0.55 * c + 0.2 for c in col], alpha=0.95,
                               transform=tr))
        if sz >= 40:
            ax.text(cx, cy, f"{o['name'].replace('_', ' ').upper()}\n{sz:.0f} m", color=WHITE, ha="center",
                    va="center", fontsize=6.5, alpha=0.9)
    for name, n in cfg["sensor_nodes"].items():
        types = [x["type"] for x in n["sensors"]]
        col = (0.35, 0.55, 1.0) if "isac" in types else CYAN
        ax.plot(*n["pos"][:2], "o", ms=8, color=col)
        title = "TELECOM 5G ISAC" if "isac" in types else ("COMMAND POST" if name == "core" else f"MAST {name.upper()}")
        dy = -44 if name == "core" else 26
        ax.text(n["pos"][0], n["pos"][1] + dy, title, color=col, ha="center", fontsize=9, fontweight="bold")
        ax.text(n["pos"][0], n["pos"][1] + dy - 14 * (1 if dy > 0 else -1), " | ".join(x.upper() for x in types),
                color=WHITE, ha="center", fontsize=7, alpha=0.8)
    # task lines
    th_by = {th["track"]: th for th in s["threats"]}
    for agent, task in s["assign"].items():
        tm = s["tel"].get(agent)
        if not tm or not task or ":" not in task:
            continue
        kind, rest = task.split(":", 1)
        try:
            tid = int(rest.split(":")[0])
        except ValueError:
            continue
        if kind in ("observe", "intercept", "divert") and tid in th_by:
            col = RED if kind == "intercept" else (AMBER if kind == "divert" else (0.3, 0.95, 0.95))
            p = th_by[tid]["pos"]
            ax.plot([tm["pos"][0], p[0]], [tm["pos"][1], p[1]], color=col, lw=2.2 if kind == "intercept" else 1.4, alpha=0.9)
    # formation links + motion trails
    ch = cfg.get("choreography") or {}
    members = [m for m in ch.get("members", []) if m in s["tel"]]
    in_form = members and all(str(s["assign"].get(m, "")).startswith("formation:") for m in members)
    if in_form and len(members) > 1:
        ph_name = str(s["assign"][members[0]]).split(":", 1)[1]
        ph = next((p for p in ch.get("phases", []) if p["name"] == ph_name), {})
        groups = [g["members"] for g in ph.get("groups", [])] or [members]
        for grp in groups:
            pts = [s["tel"][m]["pos"][:2] for m in grp if m in s["tel"]]
            if ph.get("formation") == "ring" and len(pts) > 2:
                pts = pts + [pts[0]]
            if len(pts) > 1:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], color=FRIEND, lw=1.3, alpha=0.55, ls="--")
    for name, tr in s.get("ftrails", {}).items():
        tr = list(tr)
        if len(tr) > 1 and name in s["tel"]:
            col = ICP if "intercept" in name else FRIEND
            for j in range(1, len(tr)):
                ax.plot([tr[j - 1][0], tr[j][0]], [tr[j - 1][1], tr[j][1]], color=col, lw=1.6, alpha=0.08 + 0.5 * j / len(tr))
    # friendlies
    for name, tm in sorted(s["tel"].items()):
        x, y = tm["pos"][:2]
        col = ICP if "intercept" in name else FRIEND
        ax.add_patch(Circle((x, y), 14, color=col, alpha=0.18)); ax.plot(x, y, "o", ms=8, color=col)
        task = s["assign"].get(name) or ""
        kind = task.split(":")[0].upper() if task else "STANDBY"
        kind = {"COVER": "PATROL" if task.startswith("cover:p") else "OVERWATCH"}.get(kind, kind)
        if kind == "FORMATION":
            kind = "FORMATION"
        if tm.get("rtl"):
            kind = "RETURN"
        if kind == "FORMATION":
            ax.text(x, y + 14, name.replace("swarm_", "S"), color=col, ha="center", fontsize=8.5, fontweight="bold")
            continue
        ax.text(x, y + 16, f"{name.replace('_', '-').upper()}  {int(100 * tm.get('battery', 1))}%  {kind}",
                color=col, ha="center", fontsize=8.5, fontweight="bold")
        pl = cfg["vehicles"].get(name, {}).get("payload")
        if pl:
            ax.text(x, y + 6, " | ".join(pl), color=WHITE, ha="center", fontsize=6.5, alpha=0.8)
        if s["net"].get(name, "5g") != "5g":
            ax.text(x, y + 28, f"LINK: {s['net'][name].upper()}", color=AMBER, ha="center", fontsize=8)
    # tracks
    for th in s["threats"]:
        if th["level"] == "NONE":
            continue
        col = LEVEL.get(th["level"], WHITE)
        x, y = th["pos"][:2]
        tr = list(trails[th["track"]])
        if len(tr) > 1:
            ax.plot([p[0] for p in tr], [p[1] for p in tr], color=col, lw=1.5, alpha=0.5)
        hot = th["level"] in ("SUSPECT", "THREAT")
        ax.plot(x, y, "o", ms=11 if hot else 6, color=col)
        if hot:
            pulse = 1 + 0.35 * math.sin(2 * math.pi * t / 1.2)
            ax.add_patch(Circle((x, y), 22 * pulse, fill=False, ec=col, lw=2.2))
            vx, vy = th["vel"][:2]
            ax.plot([x, x + vx * 20], [y, y + vy * 20], "--", color=col, lw=1.8)
            ax.text(x, y - 30, f"T{th['track']}  {th['level']}  {th.get('dist', 0):.0f} m  score {th['score']:.2f}",
                    color=col, ha="center", fontsize=10, fontweight="bold")
            srcs = "+".join(x_ for x_ in th.get("sources", []) if x_ != "core")
            ax.text(x, y - 44, f"seen by {srcs or '-'}", color=WHITE, ha="center", fontsize=7.5)
        else:
            ax.text(x, y - 18, f"T{th['track']} {th['level']}", color=col, ha="center", fontsize=7, alpha=0.8)
    # HUD
    order = ["NONE", "MONITOR", "VERIFY", "SUSPECT", "THREAT"]
    top = max(s["threats"], key=lambda th: (order.index(th["level"]), th["score"]), default=None)
    level = top["level"] if top else "NONE"
    mesh = sum(1 for v in s["net"].values() if v == "mesh")
    engage = "CAPTURED" if s["captured"] else ("AUTHORISED - INTERCEPTING" if s["auth"] else
                                               "DIVERT IN PROGRESS" if s["divert"] else "NONE")
    lines = [("CÚ  COMMAND & CONTROL", 13, CYAN), (f"MISSION TIME   {t:6.1f} s", 10, WHITE),
             (f"THREAT LEVEL   {level}", 11, LEVEL.get(level, WHITE)),
             (f"TRACKS         {sum(1 for th in s['threats'] if th['level'] != 'NONE')}", 9.5, WHITE),
             (f"DRONE TEAM     {len(s['tel'])} airborne" + (f"   {mesh} on mesh" if mesh else ""), 9.5, FRIEND),
             ("NETWORK        5G SA" + ("  /  mesh fallback" if mesh else "  nominal"), 9.5, AMBER if mesh else WHITE),
             ("CYBER          " + ("ALERT" if s["cyber"] else "NOMINAL"), 9.5, (0.8, 0.55, 1) if s["cyber"] else WHITE),
             (f"ENGAGEMENT     {engage}", 10, FRIEND if s["captured"] else RED if s["auth"] else WHITE)]
    if sf:
        lines.insert(1, (f"STAGE {sf.get('stage', 'SITL')} | {sf.get('authority', 'simulation').upper().replace('_', ' ')}",
                         9, (0.75, 0.6, 1.0)))
    if ch:
        lab = {p["name"]: p.get("label", p["name"]) for p in ch.get("phases", [])}
        mode = (lab.get(str(s["assign"][members[0]]).split(":", 1)[1], "") if in_form else "MISSION - autonomous tasking")
        lines.insert(2, ("SWARM MODE     " + mode.split(" - ")[0].upper(), 10, FRIEND if in_form else AMBER))
    fx = fig.add_axes([0.012, 0.62, 0.26, 0.36]); fx.axis("off"); fx.set_facecolor((0.05, 0.08, 0.14))
    fx.add_patch(Rectangle((0, 0), 1, 1, transform=fx.transAxes, fill=True, color=(0.05, 0.08, 0.14), alpha=0.85))
    fx.add_patch(Rectangle((0, 0), 1, 1, transform=fx.transAxes, fill=False, ec=CYAN, lw=1.2))
    for j, (txt, sz, col) in enumerate(lines):
        fx.text(0.05, 0.9 - j * 0.1, txt, color=col, fontsize=sz, family="monospace",
                fontweight="bold" if j in (0, 2) else "normal", transform=fx.transAxes)
    # captions
    if s["caps"]:
        h = s["caps"][-1]
        fig.text(0.6, 0.955, f"t={h['t']:.0f}s  {h['text']}", color=CAP_COL[h["kind"]], fontsize=15,
                 ha="center", va="center", fontweight="bold", wrap=True)
        hist = s["caps"][-5:-1]
        for j, c in enumerate(hist):
            fig.text(0.6, 0.11 - j * 0.026, f"t={c['t']:.0f}s  {c['text']}", color=(0.85, 0.87, 0.9),
                     fontsize=9.5, ha="center")
    fig.text(0.985, 0.012, "Project CÚ - digital twin replay (simulation)", color=(0.5, 0.55, 0.65),
             fontsize=8, ha="right")


if __name__ == "__main__":
    main()
