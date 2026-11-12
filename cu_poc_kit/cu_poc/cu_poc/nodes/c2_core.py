"""C2 core (MEC / command post): Understand -> Predict -> Decide -> Coordinate.

Runs the shared engine on data received through the network relay only:
  Perception (association, triangulation, tracking, two-level DS fusion)   RQ1
  CyberMonitor (position integrity, uncorroborated data)                   trust
  ThreatEngine (explainable, behaviour + evidence based)                    RQ3
  Coordinator (adaptive allocation, authorisation-gated interception)      RQ4
Engagement tasks are released only after a decision on /cu/operator/decision.
"""
import rclpy
from rclpy.node import Node

from .common import load_cfg, JsonPub, json_sub, ScenarioClock, sector_of
from ..core import pipeline as P
from ..core import coord as C
from ..core import copilot


class C2Core(Node):
    def __init__(self):
        super().__init__("cu_c2_core")
        self.cfg = load_cfg(self)
        self.key = self.cfg["hmac_key"].encode()
        self.clock = ScenarioClock(self)
        self.suite = P.SensorSuite(self.cfg)          # used only for expected-coverage queries
        self.perc = P.Perception(self.cfg)
        self.threat = P.ThreatEngine(self.cfg)
        self.cyber = P.CyberMonitor(self.cfg)
        self.coord = P.Coordinator(self.cfg, self.suite.node_positions())
        self.threat.divert_status = self.coord.divert_onscene
        self.threat.engaging = self.coord.engaging
        self.threat.captured = self.coord.captured
        self.friendlies = [n for n, v in self.cfg["vehicles"].items() if v["role"] == "friendly"]
        self.telemetry, self.net_status, self.threats, self.flags, self.events = {}, {}, [], [], []
        pubs = ["tracks", "fused", "threats", "alerts", "cyber", "assignments", "assignments_full",
                "decisions", "dt_state", "telemetry_log"]
        self.p = {k: JsonPub(self, f"/cu/{k}") for k in pubs}
        self.p_intent = JsonPub(self, "/cu/net/intent")
        self.p_task = {a: JsonPub(self, f"/core/task/{a}") for a in self.friendlies}
        json_sub(self, "/cu/det", lambda d: self.perc.add([d]), depth=1000)
        json_sub(self, "/cu/telemetry", self._tm)
        json_sub(self, "/cu/net_status", lambda m: self.net_status.update(m))
        json_sub(self, "/cu/operator/decision", self._decision)
        json_sub(self, "/cu/capture", lambda c: self.coord.mark_captured(c.get("track"), c.get("by", "interceptor_1")))
        json_sub(self, "/cu/events", lambda e: self.events.append({"t": self.clock.t, **e}))
        self.p_ev = JsonPub(self, "/cu/events")
        self.create_timer(0.1, self.tick)
        self.create_timer(0.5, self.coordinate)

    def _tm(self, m):
        self.telemetry[m["name"]] = m

    def _decision(self, d):
        if d.get("decision") == "AUTHORISE_DIVERT":
            self.coord.authorise_divert(d["track"])
            self.get_logger().info(f"DIVERT authorised for track {d['track']} by {d.get('by')}")
        elif d.get("decision") == "AUTHORISE":
            self.coord.authorise(d["track"])
            self.get_logger().info(f"Engagement AUTHORISED for track {d['track']} by {d.get('by')}")
        elif d.get("decision") == "DENY":
            self.coord.authorised.discard(d["track"])
        self.p["decisions"].send(d)

    def tick(self):
        if not self.clock.started:
            return
        t = self.clock.t
        tm = self.telemetry          # all friendlies (incl. returning ones) are gated as cooperative
        out = self.perc.step(t, tm)
        if out is None:
            return
        self.flags = self.cyber.step(t, tm, out["tracks"], out["fused"], self.suite, self.perc.friendly_seen_by,
                                     self.perc.friendly_seen_pos)
        self.threats, alerts = self.threat.step(t, out, tm, self.cyber)
        self.p["tracks"].send({"t": t, "tracks": out["tracks"]})
        self.p["fused"].send({"t": t, "fused": {str(k): v for k, v in out["fused"].items()}})
        self.p["threats"].send({"t": t, "threats": self.threats})
        self.p["cyber"].send({"t": t, "flags": self.flags})
        self.p["telemetry_log"].send({"t": t, "telemetry": self.telemetry})
        for a in alerts:
            self.p["alerts"].send(a)
            self.get_logger().warn(f"[t={t:.1f}] ALERT {a['level']} track {a['track']} score {a['score']}")
        self.p_intent.send({"prioritise": sorted({sector_of(th["pos"]) for th in self.threats
                                                  if th["level"] in ("SUSPECT", "THREAT")})})
        self.p["dt_state"].send(copilot.snapshot(self.threats, self.telemetry, self.flags, self.net_status,
                                                 self.events, t))

    def coordinate(self):
        if not self.clock.started:
            return                       # patrol/cover tasks are assigned from t=0, even before any track
        t = self.clock.t
        agents = []
        for n in self.friendlies:
            tm = self.telemetry.get(n)
            if tm is None or tm.get("rtl"):
                continue
            agents.append({"name": n, "pos": tm["pos"], "battery": tm.get("battery", 1.0),
                           "link": self.net_status.get(n, "5g"), "speed": self.cfg["vehicles"][n].get("speed", 10),
                           "capabilities": self.cfg["vehicles"][n]["capabilities"]})
        vis = [e for e in self.events if e.get("type") == "weather"]
        self.coord.visibility = vis[-1].get("visibility_m", 10000.0) if vis else 10000.0
        asg = self.coord.step(agents, self.threats, t)
        for note in self.coord.notes:                    # safety gate / recovery events -> log + narrator
            self.p_ev.send(note)
            self.get_logger().info(f"[t={t:.1f}] {note['type']}: {note.get('reason', note.get('track'))}")
        self.coord.notes.clear()
        for new, old in list(self.coord.inherited.items()):
            self.p["decisions"].send({"t": t, "track": new, "decision": "AUTHORISE", "requested": t,
                                      "by": f"continuity from track {old}"})
            del self.coord.inherited[new]
        self.p["assignments"].send({"t": t, "assignments": {a: tk["id"] for a, tk in asg.items()}})
        self.p["assignments_full"].send({a: tk for a, tk in asg.items()})
        for a in self.friendlies:
            self.p_task[a].send_raw(C.sign({"agent": a, "task": asg.get(a), "t": t}, self.key))


def main():
    rclpy.init()
    rclpy.spin(C2Core())


if __name__ == "__main__":
    main()
