"""Offline kinematic run of scenario CÚ-1 using the same pipeline as the ROS 2 nodes.

Usage: python -m cu_poc.offline_sim --scenario config/scenario_cu1.yaml --out runs/offline
Produces runs/<out>/log.jsonl, readable by eval/evaluate.py (same format as the ROS logger).
"""
import argparse
import heapq
import itertools
import json
import math
import os
import numpy as np
import yaml

from .core import pipeline as P
from .core import coord as C
from .core.navigation import NavModel
from .core import platform as PF


def sector_of(pos):
    return "east" if pos[0] > 0 else "west"


class Vehicle:
    def __init__(self, name, spec):
        self.name, self.spec = name, spec
        self.pos = np.array(spec["spawn"], float)
        self.vel = np.zeros(3)
        self.role = spec["role"]
        self.speed = spec.get("speed", 10.0)
        self.wp = list(spec.get("waypoints", []))
        self.battery = 1.0
        self.active = self.role == "friendly"
        self.captured = False
        self.spoof = None
        self.task = None
        self.rtl = False
        self.nav = None
        self.nav_err = np.zeros(3)

    def target(self, coord):
        if self.role != "friendly":
            if not self.active or self.captured or not self.wp:
                return None
            if np.linalg.norm(self.wp[0] - self.pos) < 3.0 and len(self.wp) > 1:
                self.wp.pop(0)
            return np.asarray(self.wp[0], float)
        if self.rtl:
            return np.array(self.spec["spawn"], float) + np.array([0, 0, 0.0])
        sp = np.asarray(coord.setpoint(self.name, self.pos.tolist(), self.task), float)
        if np.hypot(*(sp[:2] - self.pos[:2])) > 15.0 and self.pos[2] < sp[2] - 6.0 and \
                not (self.task and self.task.get("kind") == "FORMATION"):
            sp = np.array([self.pos[0], self.pos[1], sp[2]])          # climb first
        return sp

    def move(self, tgt, dt):
        if tgt is None:
            self.vel[:] = 0
            return
        spd = self.speed
        lock = (self.task or {}).get("terminal_lock") if self.role == "friendly" else None
        if lock is not None:                      # terminal phase: just faster than the target
            spd = min(self.speed, float(np.linalg.norm(lock["vel"])) + 3.0)
        d = tgt - self.pos
        n = np.linalg.norm(d)
        v = d / n * min(spd, n / max(dt, 1e-3)) if n > 1e-3 else np.zeros(3)
        v[2] = max(-1.5, min(3.0, v[2]))           # PX4-like vertical limits: descend 1.5, climb 3 m/s
        self.vel = 0.7 * self.vel + 0.3 * v       # first-order response
        self.pos = self.pos + self.vel * dt
        self.pos[2] = max(0.0, self.pos[2])
        if self.role == "friendly":
            self.battery -= dt * (1 / 1500 + np.linalg.norm(self.vel) / 30000)

    def reported(self, t):
        p = self.pos.copy() + self.nav_err
        if self.spoof and self.spoof[0] <= t <= self.spoof[1]:
            p += np.asarray(self.spoof[2])
        return p


def birds(cfg, t, rg_phase):
    b = cfg.get("birds")
    if not b or not (b["t0"] <= t <= b["t1"]):
        return []
    out = []
    for i in range(b["count"]):
        w = b["speed"] / b["radius"]
        a = w * t + rg_phase[i]
        c = np.asarray(b["center"], float)
        pos = c + np.array([b["radius"] * math.cos(a) * (0.6 + 0.1 * i),
                            b["radius"] * math.sin(a) * (0.8 + 0.05 * i), 5 * math.sin(0.3 * t + i)])
        out.append({"id": f"bird_{i}", "cls": "bird", "pos": pos.tolist()})
    return out


def run(cfg, out_dir, dt=0.1):
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, "log.jsonl"), "w")

    def log(topic, t, data):
        logf.write(json.dumps({"topic": topic, "t": round(t, 3), "data": data}) + "\n")

    key = cfg["hmac_key"].encode()
    suite = P.SensorSuite(cfg, seed=cfg.get("seed", 7))
    perc = P.Perception(cfg)
    threat = P.ThreatEngine(cfg)
    cyber = P.CyberMonitor(cfg)
    oper = P.AutoOperator(cfg["operator"]["decision_delay"], cfg)
    coord = P.Coordinator(cfg, suite.node_positions())
    threat.divert_status = coord.divert_onscene
    threat.engaging = coord.engaging
    threat.captured = coord.captured
    net = C.NetworkModel(cfg["network"], seed=cfg.get("seed", 7))
    veh = {n: Vehicle(n, s) for n, s in cfg["vehicles"].items()}
    plat = cfg.get("interceptor_platform")
    nets_left = int(plat.get("nets", 2)) if plat else None
    net_cooldown = -1.0
    rg_net = np.random.default_rng(cfg.get("seed", 7) + 500)
    if plat and "interceptor_1" in veh:
        perf = PF.evaluate(plat["airframe"], plat["net"], plat.get("battery_wh", 100.0))
        veh["interceptor_1"].speed = min(veh["interceptor_1"].speed, perf["v_max"])
        log("events", 0.0, {"t": 0.0, "type": "platform", **perf})
    nav_mode = cfg.get("navigation", {}).get("mode", "rtk")
    for i, v in enumerate(veh.values()):
        if v.role == "friendly":
            v.wp = []
            v.nav = NavModel(nav_mode, seed=cfg.get("seed", 7) * 31 + i)
    rg_phase = np.random.default_rng(3).uniform(0, 2 * math.pi, 20)
    rg_lock = np.random.default_rng(cfg.get("seed", 7) + 100)
    events = sorted(cfg["events"], key=lambda e: e["t"])
    ev_i = 0
    queue, seq = [], itertools.count()      # (deliver_t, seq, kind, payload)
    telemetry, threats, last_out = {}, [], None
    t, next_sense, next_coord = 0.0, 0.0, 0.0

    mission_done = False
    while t <= cfg["duration"]:
        # ---------------- scripted events
        while ev_i < len(events) and events[ev_i]["t"] <= t:
            e = events[ev_i]
            ev_i += 1
            log("events", t, e)
            k = e["type"]
            if k == "weather":
                suite.env.visibility_m, suite.env.night = e["visibility_m"], e.get("night", False)
            elif k == "congestion":
                net.congestion[e["sector"]] = e["factor"]
            elif k == "outage":
                net.outage[e["entity"]] = t + e["duration"]
            elif k == "battery_low":
                veh[e["entity"]].battery = 0.2
            elif k == "operator_hold":
                oper.hold(t, e["duration"])
            elif k == "gnss_spoof":
                veh[e["entity"]].spoof = (t, t + e["duration"], e["offset"])
            elif k == "fake_detections":
                suite.fakes.append({"node": e["node"], "modality": e.get("modality", "radar"),
                                    "t0": t, "t1": t + e["duration"], "start": e["start"], "vel": e["vel"]})
            elif k == "gnss_jamming":
                for v in veh.values():
                    if v.nav is not None and e.get("entity", "all") in ("all", v.name):
                        v.nav.jam(True)
                        v.jam_until = t + e["duration"]
            elif k == "tampered_message":
                msg = json.loads(C.sign({"node": "n2", "fake": True}, key))
                msg["body"]["pos"] = [0, 0, 20]
                if C.verify(json.dumps(msg), key) is None:
                    cyber.auth_failures += 1
                    log("cyber_auth", t, {"rejected": True, "source": "n2", "reason": "MAC mismatch"})
        for v in veh.values():
            if v.role != "friendly" and not v.active and t >= v.spec.get("start", 0):
                v.active = True

        # ---------------- terminal guidance: interceptor's onboard camera locks the target
        icp = veh["interceptor_1"]
        if icp.task and icp.task["kind"] == "INTERCEPT" and icp.task.get("safe", True):
            tgt = np.asarray(icp.task["target"], float)
            cands = [h for h in veh.values() if h.role == "hostile" and h.active and not h.captured
                     and np.linalg.norm(h.pos - tgt) < 25.0]
            near = min(cands, key=lambda h: np.linalg.norm(h.pos - icp.pos), default=None)
            if near is not None and np.linalg.norm(near.pos - icp.pos) < cfg.get("terminal_range", 40.0):
                if icp.task.get("terminal_lock") is None:
                    log("events", t, {"type": "terminal_lock", "entity": icp.name, "track": icp.task["track"]})
                icp.task = dict(icp.task, terminal_lock={
                    "pos": (near.pos + rg_lock.normal(0, 0.5, 3)).tolist(), "vel": near.vel.tolist()})
                perc.add([{"type": "position", "pos": icp.task["terminal_lock"]["pos"], "sigma": [1.0, 1.0, 1.0],
                           "cls": {"drone": 0.95, "bird": 0.05}, "conf": 0.95, "node": icp.name, "region": "air",
                           "sector": sector_of(icp.pos), "modality": "eo", "sensor_pos": icp.pos.tolist(),
                           "t": round(t, 3), "rel": 0.95, "seeker": True,
                           "track": icp.task.get("track")}])

        coord.t = t                                     # formation setpoints follow the mission clock
        coord.visibility = suite.env.visibility_m
        for note in coord.notes:                        # safety gate / recovery events
            log("events", note["t"], note)
        coord.notes.clear()
        # ---------------- navigation error of friendly drones
        for v in veh.values():
            if v.nav is not None:
                if getattr(v, "jam_until", None) is not None and t >= v.jam_until:
                    v.nav.jam(False)
                    v.jam_until = None
                v.nav_err = v.nav.step(dt, float(np.linalg.norm(v.vel)) * dt)

        # ---------------- motion + ground truth
        for v in veh.values():
            if v.role == "friendly" and v.battery < 0.25 and not v.rtl:
                v.rtl = True
                log("events", t, {"type": "rtl", "entity": v.name, "battery": round(v.battery, 2)})
            v.move(v.target(coord), dt)
        objects = [{"id": v.name, "cls": "drone", "pos": v.pos.tolist(),
                    "rf_emitting": v.spec.get("rf_emitting", v.role == "friendly"),
                    "rf_protocol": v.spec.get("rf_protocol", "cu-c2" if v.role == "friendly" else "unknown"),
                    "remote_id": v.spec.get("remote_id"),
                    "role": v.role,
                    "nav_pos": (v.pos + v.nav_err).tolist() if v.nav is not None else None}
                   for v in veh.values() if v.pos[2] > 2 and not v.captured]
        objects += birds(cfg, t, rg_phase)
        net.positions = {**{n: s["pos"] for n, s in cfg["sensor_nodes"].items()},
                         **{v.name: v.pos.tolist() for v in veh.values() if v.role == "friendly"}}

        # ---------------- sense (5 Hz) through the network
        if t >= next_sense:
            next_sense += 0.2
            log("gt", t, [{"id": o["id"], "cls": o["cls"], "role": o.get("role", "bird"),
                           "pos": [round(x, 2) for x in o["pos"]]} for o in objects])
            pointing = {v.name: v.task["target"] for v in veh.values()
                        if v.role == "friendly" and v.task and v.task["kind"] in ("OBSERVE", "INTERCEPT", "DIVERT")}
            dets, truth = suite.observe(t, objects, pointing)
            log("truth_dets", t, truth)
            for d in dets:
                ent = d["node"]
                delay = net.transmit(ent, d["sector"] if d["sector"] != "air" else sector_of(d["sensor_pos"]),
                                     "sensor", t)
                log("net", t, {"entity": ent, "slice": "sensor", "delay": delay})
                if delay is not None:
                    heapq.heappush(queue, (t + delay, next(seq), "det", d))
            for v in veh.values():
                if v.role == "friendly":
                    delay = net.transmit(v.name, sector_of(v.pos), "c2", t)
                    if delay is not None:
                        rp = v.reported(t)
                        heapq.heappush(queue, (t + delay, next(seq), "tm",
                                               {"name": v.name, "pos": rp.round(2).tolist(),
                                                "vel": v.vel.round(2).tolist(),
                                                "eph": v.nav.eph if v.nav is not None else 0.0,
                                                "battery": round(v.battery, 3), "auth": True}))

        # ---------------- deliveries
        while queue and queue[0][0] <= t:
            _, _, kind, p = heapq.heappop(queue)
            if kind == "det":
                perc.add([p])
            elif kind == "tm":
                telemetry[p["name"]] = p
            elif kind == "task":
                cur = veh[p["agent"]].task
                new = p["task"]
                if cur and new and cur.get("id") == new.get("id") and cur.get("terminal_lock"):
                    new = dict(new, terminal_lock=cur["terminal_lock"])
                veh[p["agent"]].task = new

        # ---------------- understand / decide
        out = perc.step(t, telemetry)
        if out is not None:
            last_out = out
            flags = cyber.step(t, telemetry, out["tracks"], out["fused"], suite, perc.friendly_seen_by,
                               perc.friendly_seen_pos)
            threats, alerts = threat.step(t, out, telemetry, cyber)
            log("tracks", t, out["tracks"])
            log("telemetry", t, telemetry)
            log("friendly_seen", t, {k: {n: round(t - tt, 2) for n, tt in v.items()}
                                     for k, v in perc.friendly_seen_by.items()})
            log("fused", t, out["fused"])
            log("threats", t, threats)
            log("cyber", t, flags)
            for a in alerts:
                log("alerts", t, a)
            for d in oper.step(t, threats, coord.authorised):
                if d["decision"] == "AUTHORISE_DIVERT":
                    coord.authorise_divert(d["track"])
                else:
                    coord.authorise(d["track"])
                log("decisions", t, d)
            # intent-based networking: prioritise sectors containing high-threat tracks
            net.prioritised = {sector_of(th["pos"]) for th in threats if th["level"] in ("SUSPECT", "THREAT")}

        # ---------------- coordinate (2 Hz) through the c2 slice
        if t >= next_coord:
            next_coord += 0.5
            agents = []
            for n, v in veh.items():
                if v.role != "friendly" or v.rtl:
                    continue
                tm = telemetry.get(n, {"pos": v.pos.tolist(), "battery": v.battery})
                agents.append({"name": n, "pos": tm["pos"], "battery": tm.get("battery", v.battery),
                               "link": net.link_state(n, t), "speed": v.speed,
                               "capabilities": cfg["vehicles"][n]["capabilities"]})
            asg = coord.step(agents, threats, t)
            for new, old in list(coord.inherited.items()):
                log("decisions", t, {"t": t, "track": new, "decision": "AUTHORISE", "requested": t,
                                      "by": f"continuity from track {old}"})
                del coord.inherited[new]
            log("assignments", t, {a: tk["id"] for a, tk in asg.items()})
            log("net_status", t, {a["name"]: a["link"] for a in agents})
            for n, v in veh.items():
                if v.role != "friendly":
                    continue
                tk = asg.get(n)
                delay = net.transmit(n, sector_of(v.pos), "c2", t)
                log("net", t, {"entity": n, "slice": "c2", "delay": delay})
                if delay is not None:
                    heapq.heappush(queue, (t + delay, next(seq), "task", {"agent": n, "task": tk}))

        # ---------------- divertible intruders turn away when shadowed (careless operator)
        for v in veh.values():
            if v.spec.get("divertible") and v.active and not v.captured and not getattr(v, "diverted", False):
                close = any(f.role == "friendly" and f.task and f.task.get("kind") == "DIVERT"
                            and np.linalg.norm(f.pos - v.pos) < 25.0 for f in veh.values())
                v.shadowed = getattr(v, "shadowed", 0.0) + (dt if close else 0.0)
                if v.shadowed >= v.spec.get("divert_after_s", 4.0):
                    v.diverted = True
                    v.wp = [list(map(float, w)) for w in v.spec["exit_route"]]
                    log("events", t, {"t": t, "type": "diverted", "target": v.name})

        # ---------------- target control: a netted drone hangs under the interceptor until recovered
        for v in veh.values():
            if v.role == "hostile" and v.captured and not getattr(v, "landed", False):
                if coord.recovering:
                    v.pos = veh["interceptor_1"].pos + np.array([0.0, 0.0, -4.0])
                elif (cfg.get("safety") or {}).get("recovery_area"):
                    v.pos = np.array([v.pos[0], v.pos[1], 0.0])
                    v.landed = True

        # ---------------- engagement outcome (simulated net capture)
        icp = veh["interceptor_1"]
        for v in veh.values():
            if v.role == "hostile" and v.active and not v.captured and v.pos[2] > 2:
                if np.linalg.norm(icp.pos - v.pos) < cfg["capture_radius"] + 1.5 and \
                        icp.task and icp.task["kind"] == "INTERCEPT" and icp.task.get("safe", True) \
                        and t >= net_cooldown:
                    if plat:                                    # net shot with modelled success probability
                        if nets_left <= 0:
                            continue
                        closing = float(np.linalg.norm(icp.vel - v.vel))
                        if closing > plat.get("max_fire_closing", 9.0):
                            continue                            # fire control: hold until closing speed is low
                        nets_left -= 1
                        p_cap = PF.evaluate(plat["airframe"], plat["net"], plat.get("battery_wh", 100.0),
                                            closing_speed=closing)["p_capture"]
                        if rg_net.random() > p_cap:
                            net_cooldown = t + 4.0
                            log("events", t, {"t": t, "type": "net_miss", "target": v.name,
                                              "closing": round(closing, 1), "p": p_cap, "nets_left": nets_left})
                            continue
                    v.captured = True
                    coord.mark_captured(icp.task["track"])
                    log("capture", t, {"target": v.name, "by": icp.name, "track": icp.task["track"]})
            if v.role == "hostile" and v.active and not v.captured and \
                    np.linalg.norm(v.pos[:2] - np.asarray(cfg["zones"]["asset_pos"][:2])) < 10:
                if not getattr(v, "reached", False):
                    v.reached = True
                    log("breach", t, {"target": v.name})
        if not mission_done and t >= cfg["duration"] - 1.0:
            mission_done = True
            log("events", t, {"t": t, "type": "mission_complete"})
        t += dt
    logf.close()
    return os.path.join(out_dir, "log.jsonl")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default=os.path.join(os.path.dirname(__file__), "..", "config",
                                                       "scenario_cu1.yaml"))
    ap.add_argument("--out", default="runs/offline")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.scenario))
    path = run(cfg, a.out)
    print("log written to", path)


if __name__ == "__main__":
    main()
