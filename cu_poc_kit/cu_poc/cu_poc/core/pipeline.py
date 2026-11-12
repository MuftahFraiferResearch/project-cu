"""Pipeline engine shared by the ROS 2 nodes and the offline simulator.

SensorSuite  -> detections            (sense)
Perception   -> tracks + fused belief (understand, RQ1)
ThreatEngine -> threats + alerts      (predict / decide, RQ3)
CyberMonitor -> integrity flags       (trust)
Coordinator  -> task assignments      (respond / coordinate, RQ4)
AutoOperator -> human-authorisation stand-in for repeatable runs
"""
import math
import numpy as np

from . import sensors as S
from . import fusion as F
from . import tracking as T
from . import threat as TH
from . import coord as C
from . import ai_models as AI
from .formation import Choreography


# ======================================================================= sense
class SensorSuite:
    IMAGING = ("eo", "thermal", "radar", "isac")

    def __init__(self, cfg, seed=7):
        self.rg = np.random.default_rng(seed)
        self.env = S.Env()
        self.obstacles = cfg.get("obstacles", [])
        self.ground = {}
        for name, n in cfg["sensor_nodes"].items():
            self.ground[name] = {"pos": n["pos"], "region": n["region"], "sector": n.get("sector", "core"),
                                 "models": [S.build_with_rate(s) for s in n["sensors"]]}
        self.air = {name: [S.build_with_rate(s) for s in spec]
                    for name, spec in cfg.get("airborne_sensors", {}).items()}
        self.fakes = []     # active fake-injection specs
        self.asset = list(cfg["zones"]["asset_pos"])
        self.next_due = {}  # (node, model index) -> next scan time (heterogeneous update rates)

    def node_positions(self):
        return [n["pos"] for n in self.ground.values()]

    def los(self, a, b):
        return S.line_of_sight(a, b, self.obstacles) if self.obstacles else True

    def _node_rel(self, node, pos, modalities):
        if not self.los(node["pos"], pos):
            return 0.0
        _, _, rng = S.az_el_range(node["pos"], pos)
        return max([m.reliability(rng, self.env) for m in node["models"] if m.modality in modalities] or [0.0])

    def expected_reliability(self, pos, exclude=None):
        """Best expected detection reliability of any other ground imaging sensor at pos
        (line of sight included)."""
        return max([self._node_rel(n, pos, self.IMAGING) for name, n in self.ground.items() if name != exclude]
                   or [0.0])

    def expected_nodes(self, pos, thr=0.7):
        """Ground nodes whose imaging sensors should clearly detect a drone at pos (with LOS)."""
        return [name for name, n in self.ground.items() if self._node_rel(n, pos, ("eo", "thermal", "radar")) > thr]

    def count_expected(self, pos, thr=0.6):
        return sum(1 for n in self.ground.values() if self._node_rel(n, pos, ("eo", "thermal", "radar")) > thr)

    def _due(self, node, i, m, t):
        key = (node, i)
        if t + 1e-6 < self.next_due.get(key, -1.0):
            return False
        self.next_due[key] = t + 1.0 / max(getattr(m, "rate_hz", S.DEFAULT_RATE_HZ), 0.1)
        return True

    def observe(self, t, objects, pointing=None):
        """objects: list of {id, cls, pos, ...}; pointing: {airborne_name: target_pos}
        for gimballed cameras (default: looking outward from the asset).
        Each sensor scans at its own rate; LOS-limited modalities are blocked by obstacles.
        Returns (detections, truth_log)."""
        pointing = pointing or {}
        nav_err = {o["id"]: [o["nav_pos"][i] - o["pos"][i] for i in range(3)]
                   for o in objects if o.get("nav_pos") is not None}
        dets, truth = [], []
        nodes = [(name, n["pos"], n["region"], n["sector"], n["models"]) for name, n in self.ground.items()]
        for name, models in self.air.items():
            me = next((o for o in objects if o["id"] == name), None)
            if me is not None and me["pos"][2] > 5:
                tgt = pointing.get(name)
                p = np.asarray(me["pos"], float)
                if tgt is not None:
                    look = np.asarray(tgt, float) - p
                else:                                   # outward from the protected asset
                    look = np.array([p[0], p[1], 0.0]) - np.asarray(self.asset[:2] + [0.0])
                    if np.linalg.norm(look) < 1.0:
                        look = np.array([1.0, 0.0, 0.0])
                n = np.linalg.norm(look)
                for m in models:
                    if hasattr(m, "look"):
                        m.look = look / n if n > 1e-3 else None
                nodes.append((name, list(me["pos"]), "air", "air", models))
        for node, spos, region, sector, models in nodes:
            active = [(i, m) for i, m in enumerate(models) if self._due(node, i, m, t)]
            if not active:
                continue
            for obj in objects:
                if obj["id"] == node:
                    continue
                visible = None
                for i, m in active:
                    if m.modality in S.LOS_MODALITIES:
                        if visible is None:
                            visible = self.los(spos, obj["pos"])
                        if not visible:
                            continue
                    d = m.observe(spos, obj, self.env, self.rg)
                    if d is None:
                        continue
                    _, _, rng = S.az_el_range(spos, obj["pos"])
                    rep = spos
                    if node in nav_err:                    # navigation error of the observing drone
                        e = nav_err[node]
                        rep = [spos[i] + e[i] for i in range(3)]
                        if d["type"] == "position":
                            d["pos"] = [round(d["pos"][i] + e[i], 2) for i in range(3)]
                    d.update({"node": node, "region": region, "sector": sector, "modality": m.modality,
                              "sensor_pos": [round(v, 2) for v in rep], "t": round(t, 3),
                              "rel": round(m.reliability(rng, self.env), 3)})
                    dets.append(d)
                    truth.append({"t": t, "node": node, "modality": m.modality, "truth": obj["id"]})
        for f in self.fakes:
            if f["t0"] <= t <= f["t1"]:
                p = np.asarray(f["start"]) + np.asarray(f["vel"]) * (t - f["t0"])
                n = self.ground[f["node"]]
                d = {"type": "position", "pos": p.round(2).tolist(), "sigma": [4, 4, 6],
                     "cls": {"drone": 0.8, "bird": 0.2}, "conf": 0.8, "node": f["node"],
                     "region": n["region"], "sector": n["sector"], "modality": f.get("modality", "radar"),
                     "sensor_pos": n["pos"], "t": round(t, 3), "rel": 0.8}
                dets.append(d)
                truth.append({"t": t, "node": f["node"], "modality": d["modality"], "truth": "FAKE"})
        return dets, truth


# ================================================================== understand
class Perception:
    def __init__(self, cfg):
        self.tracker = T.Tracker(gate=cfg.get("tracker_gate", 16.0), model=cfg.get("tracker_model", "cv"))
        self.evidence = F.TrackEvidence(ttl=cfg.get("evidence_ttl", 3.0))
        self.window = []
        self.window_s = cfg.get("assoc_window", 0.4)
        self.t_last = None
        self.rid_node, self.rid_pos, self.rid_range = None, None, 0.0
        self.friendly_seen = {}
        self.friendly_seen_by = {}
        self.friendly_seen_pos = {}
        self.friendly_rf = set(cfg.get("friendly_rf_protocols", ["cu-c2"]))
        ai = cfg.get("ai", {})
        self.ai_on = ai.get("enabled", True)
        self.predictor, self.anomaly = AI.load_models(ai.get("model_path")) if self.ai_on else (None, None)
        self.asset_xy = tuple(cfg["zones"]["asset_pos"][:2])
        for name, n in cfg["sensor_nodes"].items():
            for spec in n["sensors"]:
                if spec["type"] == "rid":
                    self.rid_node, self.rid_pos, self.rid_range = name, n["pos"], spec.get("max_range", 1000)

    def add(self, dets):
        self.window.extend(dets)

    def step(self, t, telemetry=None):
        if self.t_last is not None and t - self.t_last < self.window_s:
            return None
        self.t_last = t
        dets, self.window = self.window, []
        # seeker locks update the locked track directly (no association, no duplicate track)
        seek = [d for d in dets if d.get("seeker") and d.get("track") in self.tracker.tracks]
        dets = [d for d in dets if d not in seek]
        for d in seek:
            tr = self.tracker.tracks[d["track"]]
            tr.predict(t)
            tr.update(d["pos"], d["sigma"])
            self.tracker.last_update[d["track"]] = t
            self._add_evidence(d["track"], d)
        # RF protocol fingerprinting: emissions of the friendly swarm's own links are known
        dets = [d for d in dets if not (d["modality"] == "rf" and d.get("protocol") in self.friendly_rf)]
        dets = self._gate_friendlies(t, dets, telemetry or {})
        pos_meas = [d for d in dets if d["type"] == "position"]
        bearings = [d for d in dets if d["type"] == "bearing"]
        tri = T.triangulate(bearings)
        meas = [{"pos": d["pos"], "sigma": d["sigma"], "dets": [d]} for d in pos_meas]
        paired = set()
        for m in tri:
            i, j = m["idx"]
            paired |= {i, j}
            meas.append({"pos": m["pos"], "sigma": m["sigma"], "dets": [bearings[i], bearings[j]]})
        meas = T.cluster(meas)
        assoc = self.tracker.step(t, meas)
        for src, dst in self.tracker.merged.items():
            self.evidence.merge(src, dst)
        merged = self.tracker.merged
        for mi, tid in assoc:
            tid = merged.get(tid, tid)
            for d in meas[mi]["dets"]:
                self._add_evidence(tid, d)
        for bi, b in enumerate(bearings):
            if bi in paired:
                continue
            tid = self.tracker.assign_bearing(b)
            if tid is not None:
                self._add_evidence(tid, b)
        confirmed = self.tracker.confirmed()
        self.evidence.prune(t, live_tracks=set(self.tracker.tracks))
        self._remote_id_absence(t, confirmed)
        tracks, fused = [], {}
        for tid, tr in confirmed.items():
            path, anomaly, model = tr.predict_path(), 0.0, "cv"
            if self.ai_on and self.predictor is not None and len(tr.hist) >= AI.HIST:
                path = self.predictor.predict(tr.hist)
                model = "ai" if self.predictor.mlp is not None and AI.manoeuvring(tr.hist[-AI.HIST:]) else "cv"
            if self.ai_on and self.anomaly is not None and len(tr.hist) >= 12:
                anomaly = self.anomaly.score(AI.behaviour_features(tr.hist[-12:], self.asset_xy))
            tracks.append({"id": tid, "pos": tr.pos.round(2).tolist(), "vel": tr.vel.round(2).tolist(),
                           "sigma": float(np.sqrt(np.trace(tr.P[:3, :3]) / 3)), "hits": tr.hits,
                           "age": round(t - tr.created, 1), "path": path, "pred_model": model,
                           "anomaly": round(anomaly, 3)})
            fused[tid] = self.evidence.fuse(tid)
        return {"t": t, "tracks": tracks, "fused": fused}

    @staticmethod
    def _points_at(b, pos, tol_deg=1.5, tol_m=8.0):
        """True if bearing b points at pos within an angular tolerance that also
        covers a positional uncertainty tol_m (telemetry latency + GNSS error)."""
        az, el, rng = S.az_el_range(b["sensor_pos"], pos)
        tol_deg = max(tol_deg, math.degrees(math.atan2(tol_m, max(rng, 1.0))))
        da = abs((az - b["az"] + math.pi) % (2 * math.pi) - math.pi)
        if math.degrees(da) > tol_deg * (4 if b.get("el") is None else 1):
            return False
        return b.get("el") is None or math.degrees(abs(el - b["el"])) < tol_deg * 1.5

    def _gate_friendlies(self, t, dets, telemetry):
        """Cooperative-target gating: detections consistent with an authenticated
        friendly's reported position confirm that friendly (position integrity) and
        are removed from unknown-target tracking. A spoofed friendly's real
        detections no longer match its report, so they are tracked as unknown."""
        keep, confirm = [], {}
        for d in dets:
            if d.get("seeker"):                  # interceptor seeker lock: authoritative, never gated
                keep.append(d)
                continue
            owner, best = None, None
            for name, tm in telemetry.items():
                if name == d["node"] or not tm.get("auth", True):
                    continue
                eph = float(tm.get("eph", 0.0))           # friendly's self-reported accuracy
                if d["type"] == "position":
                    if d.get("rid"):
                        continue
                    err = float(np.linalg.norm(np.asarray(d["pos"]) - np.asarray(tm["pos"])))
                    ok = err < 3.0 * max(d["sigma"]) + 5.0 + 2.0 * eph
                else:
                    az, el, rng = S.az_el_range(d["sensor_pos"], tm["pos"])
                    err = abs((az - d["az"] + math.pi) % (2 * math.pi) - math.pi) * rng
                    ok = self._points_at(d, tm["pos"], tol_deg=1.0, tol_m=8.0 + 2.0 * eph)
                if ok and d["modality"] in ("eo", "thermal", "radar", "lidar"):   # precise sensors only
                    self.friendly_seen_by.setdefault(name, {})[d["node"]] = t
                    self.friendly_seen_pos[name] = (t, list(tm["pos"]))   # the position actually confirmed
                if ok and (best is None or err < best):      # nearest matching friendly owns it
                    owner, best = name, err
            if owner is not None and self._closer_to_unknown(d, best, telemetry[owner].get("vel")):
                owner = None                                  # e.g. hostile next to a pursuing interceptor
            if owner is None:
                keep.append(d)
            elif d["type"] == "position":
                self.friendly_seen[owner] = t          # a position fix confirms integrity
            else:
                confirm.setdefault(owner, set()).add(d["node"])
        for owner, nodes in confirm.items():           # or bearings from >= 2 independent nodes
            if len(nodes) >= 2:
                self.friendly_seen[owner] = t
        return keep

    def _closer_to_unknown(self, d, friendly_err, friendly_vel=None):
        """Keep a detection for an unknown track that explains it better, but only if
        that track moves differently from the friendly (e.g. target vs pursuer);
        a track moving with the friendly is the friendly's own ghost."""
        v_f = np.asarray(friendly_vel if friendly_vel is not None else [0, 0, 0], float)
        for tr in self.tracker.confirmed().values():
            if np.linalg.norm(tr.vel - v_f) < 4.0 or tr.t - tr.created < 5.0 or tr.hits < 10:
                continue                                     # only established tracks qualify
            if d["type"] == "position":
                err = float(np.linalg.norm(np.asarray(d["pos"]) - tr.pos))
            else:
                az, el, rng = S.az_el_range(d["sensor_pos"], tr.pos)
                err = abs((az - d["az"] + math.pi) % (2 * math.pi) - math.pi) * rng
            if err < 0.5 * friendly_err and err < 6.0:     # clearly better explained by the unknown
                return True
        return False

    def _triangulate_grouped(self, bearings, telemetry):
        """Cooperative-target handling: bearings consistent with a friendly's
        authenticated reported position are triangulated only among themselves,
        which removes ghost intersections between friendly and unknown rays."""
        groups = {}
        for i, b in enumerate(bearings):
            label = None
            for name, tm in telemetry.items():
                if name != b["node"] and tm.get("auth", True) and self._points_at(b, tm["pos"]):
                    label = name
                    break
            groups.setdefault(label, []).append(i)
        out = []
        for label, idx in groups.items():
            sub = [bearings[i] for i in idx]
            for m in T.triangulate(sub):
                a, c = m["idx"]
                m["idx"] = (idx[a], idx[c])
                m["friendly"] = label
                out.append(m)
        return out

    def _remote_id_absence(self, t, confirmed):
        """Negative evidence: a drone inside Remote ID coverage that broadcasts no ID."""
        if self.rid_node is None:
            return
        for tid, tr in confirmed.items():
            nodes = self.evidence.store.get(tid, {})
            core = nodes.get(self.rid_node, {})
            if "rid" in core:
                core.pop("rid_absent", None)
                continue
            if np.linalg.norm(tr.pos - np.asarray(self.rid_pos)) > self.rid_range:
                continue
            if t - tr.created < 4.0 or not any(m in ("eo", "thermal", "radar", "rf", "acoustic", "isac", "lidar")
                                               for mods in nodes.values() for m in mods):
                continue
            self.evidence.add(tid, self.rid_node, "core", "rid_absent", t,
                              F.evidence_from_detection({"modality": "rid_absent"}), 0.7)

    def _add_evidence(self, tid, d):
        self.evidence.add(tid, d["node"], d["region"], d["modality"], d["t"],
                          F.evidence_from_detection(d), d.get("rel", 0.5))


# ================================================================ trust
class CyberMonitor:
    def __init__(self, cfg):
        self.cfg = cfg
        self.missing_since = {}
        self.last_good = {}
        self.single_since = {}
        self.flags = {}          # key -> {kind, subject, t, note}
        self.history = {}        # friendly -> recent reported positions
        self.dr = {}             # friendly -> (t, dead-reckoned true position since last confirmation)
        self.last_vel = {}
        self.auth_failures = 0
        self.track_link = {}     # track id -> spoofed friendly it was associated with (sticky)

    def step(self, t, telemetry, tracks, fused, sensor_suite, friendly_seen_by=None, friendly_seen_pos=None):
        live = set()
        friendly_seen_by = friendly_seen_by or {}
        for name, tm in telemetry.items():
            self.last_vel[name] = tm.get("vel", [0.0, 0.0, 0.0])
            hist = self.history.setdefault(name, [])
            hist.append((t, list(tm["pos"])))
            while hist and t - hist[0][0] > 15.0:
                hist.pop(0)
            if tm["pos"][2] < 10 or t < self.cfg.get("cyber_warmup", 30):
                continue
            # the ground nodes that should clearly see this friendly at its reported position
            expected = sensor_suite.expected_nodes(tm["pos"])
            seen_by = friendly_seen_by.get(name, {})
            silent = [n for n in expected if t - seen_by.get(n, -1e9) > 2.0]
            fresh = [n for n in expected if t - seen_by.get(n, -1e9) <= 0.5]
            conf = (friendly_seen_pos or {}).get(name)
            if fresh and conf is not None and t - conf[0] <= 0.5:
                self.last_good[name] = conf[1]            # the position a sensor actually confirmed
                self.dr[name] = (conf[0], list(conf[1]))
            elif name in self.dr:                         # dead-reckon the true position
                t0, p0 = self.dr[name]
                vel = tm.get("vel", [0.0, 0.0, 0.0])
                self.dr[name] = (t, [p0[i] + vel[i] * (t - t0) for i in range(3)])
            if not expected or len(silent) < len(expected):
                self.missing_since.pop(name, None)
            else:
                self.missing_since.setdefault(name, t)
                if t - self.missing_since[name] > 4.0:
                    key = f"pos:{name}"
                    live.add(key)
                    t0 = self.missing_since[name] - 3.0      # before the 2 s sighting window
                    pre = [pos for (tt, pos) in self.history.get(name, []) if tt <= t0]
                    self.flags.setdefault(key, {"kind": "position_integrity", "subject": name, "t": t,
                                                "pre_anomaly": pre[-1] if pre else None,
                                                "note": f"Reported position of '{name}' not confirmed by "
                                                        f"{', '.join(silent)}, which should see it "
                                                        f"(possible GNSS spoofing)",
                                                "last_good": self.last_good.get(name)})
        for tr in tracks:
            f = fused.get(tr["id"])
            if f is None:
                continue
            imaging = {"eo", "thermal", "radar", "lidar"}
            sensing = [n for n, v in f["nodes"].items() if set(v["modalities"]) & imaging]
            silent = [n for n in sensor_suite.expected_nodes(tr["pos"]) if n not in sensing]
            if len(sensing) == 1 and silent:
                self.single_since.setdefault(tr["id"], t)
                if t - self.single_since[tr["id"]] > 6.0:
                    key = f"single:{tr['id']}"
                    live.add(key)
                    self.flags.setdefault(key, {"kind": "uncorroborated", "subject": tr["id"], "t": t,
                                                "note": f"Track {tr['id']} reported only by "
                                                        f"{sensing[0]}; {', '.join(silent)} should see it "
                                                        f"but report nothing (possible injected data)"})
            else:
                self.single_since.pop(tr["id"], None)
        for k in live:
            self.flags[k]["last_live"] = t
        for k in list(self.flags):                       # latch: clear only after a hold period
            if k not in live and t - self.flags[k].get("last_live", t) > self.cfg.get("cyber_hold_s", 10.0):
                del self.flags[k]
        subjects = {f["subject"] for f in self.flags.values() if f["kind"] == "position_integrity"}
        self.track_link = {k: v for k, v in self.track_link.items() if v in subjects}
        return list(self.flags.values())

    def note_for_track(self, tr):
        for fl in self.flags.values():
            if fl["kind"] == "uncorroborated" and fl["subject"] == tr["id"]:
                return fl["note"]
            if fl["kind"] == "position_integrity":
                dr = self.dr.get(fl["subject"], (None, None))[1]
                if dr is not None:
                    # dead-reckoned true position is accurate: tight gate + moving like the friendly.
                    # The association is sticky: a noisy velocity estimate on one update must not
                    # release the track and re-raise it as a new SUSPECT/THREAT alert.
                    vel = self.last_vel.get(fl["subject"], [0.0, 0.0, 0.0])
                    d = float(np.linalg.norm(np.asarray(dr) - np.asarray(tr["pos"])))
                    dv = float(np.linalg.norm(np.asarray(vel) - np.asarray(tr["vel"])))
                    linked = self.track_link.get(tr["id"]) == fl["subject"]
                    if (d < 30 and dv < 5.0) or d < 10 or (linked and d < 40):
                        self.track_link[tr["id"]] = fl["subject"]
                        return fl["note"] + f"; track {tr['id']} matches that friendly's true motion"
                    continue
                for ref in (fl.get("last_good"), fl.get("pre_anomaly")):
                    if ref is not None and np.linalg.norm(np.asarray(ref) - np.asarray(tr["pos"])) < 80:
                        return fl["note"] + f"; track {tr['id']} may be that friendly"
        return None


# ===================================================================== decide
class ThreatEngine:
    def __init__(self, cfg):
        self.zones = cfg["zones"]
        self.levels = {}
        self.alerts = []
        self.identity = {}
        self.verified = set()
        self.threat_since = {}
        self.persist_s = cfg.get("threat_persist_s", 3.0)
        self.min_hit_rate = cfg.get("min_hit_rate", 1.0)
        self.down_since = {}
        self.down_hold_s = cfg.get("downgrade_hold_s", 2.0)
        resp = cfg.get("response", {})
        self.graduated = bool(resp.get("graduated", False))
        self.divert_window = float(resp.get("divert_window_s", 12.0))
        self.anomaly_thr = float(resp.get("escalate_anomaly", 0.6))
        self.divert_status = {}          # track -> seconds a diverting drone has been on scene
        self.engaging = {}               # friendly -> track it is engaging (INTERCEPT/DIVERT)
        self.captured = set()            # tracks resolved by capture (shared with the Coordinator)
        self.authority = (cfg.get("safety") or {}).get("authority", "simulation")

    def step(self, t, perception_out, telemetry, cyber):
        threats = []
        new_alerts = []
        for tr in perception_out["tracks"]:
            fused = perception_out["fused"].get(tr["id"])
            if tr["id"] in self.captured:           # netted target carried by the interceptor: resolved
                self.levels[tr["id"]] = "NONE"
                threats.append({"level": "NONE", "score": 0.0, "identity": None, "captured": True,
                                "engagement_recommended": False, "track": tr["id"], "pos": tr["pos"],
                                "vel": tr["vel"], "path": tr["path"], "sigma": round(tr.get("sigma", 0.0), 2),
                                "sources": sorted(fused["nodes"]) if fused else [], "t": t,
                                "fused": fused["summary"] if fused else None,
                                "conflict": fused["conflict"] if fused else None,
                                "regions": fused["regions"] if fused else {}, "verify": False,
                                "evidence": ["Target captured: netted and under friendly control"]})
                continue
            # friendlies are removed upstream by cooperative-target gating; a residual track that
            # sits on a friendly and moves with it is re-identified (tight gate)
            eph_max = max([float(v.get("eph", 0.0)) for v in telemetry.values()] or [0.0])
            # a friendly engaging this very track shadows it by design -> not a ghost of that friendly;
            # any other track moving with an engaging friendly is still that friendly's ghost
            ident = self._duplicate_of_friendly(tr, None, None, {k: v for k, v in telemetry.items()
                                                                  if self.engaging.get(k) != tr["id"]},
                                                gate=15.0 + 2.0 * eph_max, dv=4.0)
            if fused is None:
                verify = True
            elif tr["id"] in self.verified:      # hysteresis once verified
                verify = F.needs_verification(fused, bel_min=0.4, k_max=0.5)
            else:
                verify = F.needs_verification(fused)
            if not verify:
                self.verified.add(tr["id"])
            res = TH.assess(tr, fused, self.zones, identity=ident,
                            cyber_note=cyber.note_for_track(tr), verify=verify)
            res.update({"track": tr["id"], "pos": tr["pos"], "vel": tr["vel"], "path": tr["path"],
                        "sigma": round(tr.get("sigma", 0.0), 2),
                        "sources": sorted(fused["nodes"]) if fused else [],
                        "t": t, "fused": fused["summary"] if fused else None,
                        "conflict": fused["conflict"] if fused else None,
                        "regions": fused["regions"] if fused else {}, "verify": verify})
            if tr["pos"][2] < 2.0:                 # at ground level: clutter, not engageable
                res["level"], res["engagement_recommended"] = "MONITOR", False
                res["evidence"].append("At ground level: treated as clutter")
            if self.authority == "monitor_only" and res.get("engagement_recommended"):
                res["engagement_recommended"] = False
                res["report_recommended"] = True
                res["evidence"].append("No engagement authority (monitor only): report to the authorities")
            if self.graduated and res["level"] in ("SUSPECT", "THREAT") and not res.get("identity"):
                self._graduated(t, tr, res)
            rate = tr["hits"] / max(tr["age"], 1.0)
            if res["engagement_recommended"] and rate < self.min_hit_rate:
                res["engagement_recommended"] = False
                res["evidence"].append(f"Track support too sparse ({rate:.1f} updates/s) for engagement")
            if res["level"] == "THREAT":
                self.threat_since.setdefault(tr["id"], t)
                if t - self.threat_since[tr["id"]] < self.persist_s:
                    res["engagement_recommended"] = False
                    res["evidence"].append("THREAT must persist before engagement is recommended")
            else:
                self.threat_since.pop(tr["id"], None)
            prev = self.levels.get(tr["id"], "NONE")
            # downgrade hysteresis: a lower level must persist before it replaces a higher one
            if TH.LEVELS.index(res["level"]) < TH.LEVELS.index(prev) and not res.get("identity") \
                    and not (res["level"] == "VERIFY" and any("Cyber flag" in e for e in res["evidence"])):
                self.down_since.setdefault(tr["id"], t)
                if t - self.down_since[tr["id"]] < self.down_hold_s:
                    res["level"] = prev
                    res["engagement_recommended"] = False if prev != "THREAT" else res["engagement_recommended"]
            else:
                self.down_since.pop(tr["id"], None)
            if TH.LEVELS.index(res["level"]) > TH.LEVELS.index(prev) and res["level"] in ("SUSPECT", "THREAT"):
                al = {"t": t, "track": tr["id"], "level": res["level"], "score": res["score"],
                      "engagement_recommended": res["engagement_recommended"], "evidence": res["evidence"]}
                new_alerts.append(al)
                self.alerts.append(al)
            self.levels[tr["id"]] = res["level"]
            threats.append(res)
        return threats, new_alerts



    def _graduated(self, t, tr, res):
        """Graduated passive response: observe -> DIVERT -> INTERCEPT.
        Divert first (a drone shadows the intruder so a careless operator turns away); intercept
        only if the divert has failed for divert_window s on scene, the intruder is inside the
        protected zone, or its behaviour is anomalous (inconsistent with a careless operator)."""
        tid = tr["id"]
        an = float(tr.get("anomaly", 0.0))
        inside = res["dist"] < self.zones["protected_radius"]
        on_scene = self.divert_status.get(tid, 0.0)
        res["divert_recommended"] = not inside and an < self.anomaly_thr
        escalate = inside or an >= self.anomaly_thr or on_scene >= self.divert_window
        if res["level"] == "THREAT" and not escalate:
            res["engagement_recommended"] = False
            res["evidence"].append(f"Graduated response: divert first ({on_scene:.0f}/{self.divert_window:.0f} s on scene)")
        elif res["level"] == "THREAT" and escalate:
            why = ("inside protected zone" if inside else "behaviour anomalous - not a careless operator"
                   if an >= self.anomaly_thr else "did not turn away when diverted")
            res["evidence"].append(f"Graduated response: escalate to interception ({why})")
            res["divert_recommended"] = False

    @staticmethod
    def _duplicate_of_friendly(tr, idmap, tracks, telemetry, gate=30.0, dv=6.0):
        """Cooperative-track rule: an unidentified track close to an authenticated friendly
        and moving with it is a duplicate/ghost of that friendly. A hostile next to a
        friendly (e.g. during interception) moves differently and is not absorbed."""
        for name, tm in telemetry.items():
            if not tm.get("auth", True):
                continue
            if np.linalg.norm(np.asarray(tm["pos"]) - np.asarray(tr["pos"])) > gate:
                continue
            v_f = np.asarray(tm.get("vel", [0, 0, 0]), float)
            if np.linalg.norm(np.asarray(tr["vel"]) - v_f) < dv:
                return name
        return None


class AutoOperator:
    """Stand-in for the human operator (repeatable runs). Authorises engagement
    recommendations after a decision delay, unless an operator hold is active."""

    def __init__(self, delay=6.0, cfg=None):
        self.delay = delay
        self.pending = {}
        self.hold_until = -1.0
        self.decisions = []
        self.divert_pending, self.divert_done = {}, set()
        self.reported = set()
        self.report_to = (cfg.get("safety") or {}).get("report_to", "the authorities") if cfg else "the authorities"
        self.divert_delay = 4.0          # a divert is a lower-consequence decision

    def hold(self, t, duration):
        self.hold_until = t + duration

    def step(self, t, threats, already_authorised=()):
        out = []
        for th in threats:
            if th["engagement_recommended"] and th["track"] not in self.pending \
                    and th["track"] not in already_authorised:
                self.pending[th["track"]] = t
        for th in threats:
            if th.get("divert_recommended") and th["track"] not in self.divert_done \
                    and th["track"] not in already_authorised:
                self.divert_pending.setdefault(th["track"], t)
        for tid, t0 in list(self.divert_pending.items()):
            if t - t0 >= self.divert_delay and t >= self.hold_until:
                d = {"t": t, "track": tid, "decision": "AUTHORISE_DIVERT", "requested": t0, "by": "auto-operator"}
                out.append(d)
                self.decisions.append(d)
                self.divert_done.add(tid)
                del self.divert_pending[tid]
        for th in threats:                       # monitor-only authority: report, never engage
            if th.get("report_recommended") and th["track"] not in self.reported:
                self.reported.add(th["track"])
                d = {"t": t, "track": th["track"], "decision": "REPORT", "requested": t, "by": "auto-operator",
                     "to": self.report_to}
                out.append(d)
                self.decisions.append(d)
        still = {th["track"] for th in threats if th["engagement_recommended"]}
        for tid, t0 in list(self.pending.items()):
            if self.pending[tid] is None:
                continue
            if tid not in still:                 # recommendation withdrawn (e.g. cyber flag): re-check
                del self.pending[tid]
                continue
            if t - t0 >= self.delay and t >= self.hold_until:
                d = {"t": t, "track": tid, "decision": "AUTHORISE", "requested": t0, "by": "auto-operator"}
                out.append(d)
                self.decisions.append(d)
                self.pending[tid] = None
        return out


# =================================================================== respond
class Coordinator:
    def __init__(self, cfg, sensor_positions):
        self.cfg = cfg
        self.sensor_positions = sensor_positions
        self.authorised = set()
        self.captured = set()
        self.assignments = {}
        self.last_auth_state = {}
        self.inherited = {}
        self.divert_auth = set()
        self._t_last = None
        self.divert_onscene = {}         # track -> seconds a diverting drone has been within 40 m
        self.engaging = {}
        self.choreo = Choreography(cfg)  # swarm formation flight (CU-4)
        sf = cfg.get("safety") or {}
        self.safety = sf
        self.authority = sf.get("authority", "simulation")          # monitor_only | controlled_trial | simulation
        self.visibility = 10000.0
        self.notes = []                  # safety / recovery events for the log and the narrator
        self.gate_state = {}             # track -> last gate verdict
        self.recovering = None           # {"agent", "target"} while a captured drone is carried away
        self.recovered = set()
        self._agent_pos = {}
        self.t = 0.0
        self.formation_mode = False
        self.resume_t = None

    def authorise(self, track_id):
        self.authorised.add(track_id)

    def mark_captured(self, track_id, agent="interceptor_1"):
        self.captured.add(track_id)
        self.hot_until = -1.0                         # threat resolved: the swarm may regroup now
        ra = (self.safety or {}).get("recovery_area")
        if ra and track_id not in self.recovered:     # target control: carry the netted drone away
            self.recovering = {"agent": agent, "track": track_id, "target": [float(ra[0]), float(ra[1]), 25.0]}

    def _carry_authorisation(self, t, threats, gate=40.0, horizon=6.0):
        """Track continuity: if an authorised track is lost and a new THREAT track
        appears where it was heading, the authorisation carries over."""
        live = {th["track"]: th for th in threats}
        for tid in list(self.authorised):
            if tid in live:
                self.last_auth_state[tid] = (t, live[tid]["pos"], live[tid]["vel"])
        for tid, (t0, pos, vel) in list(self.last_auth_state.items()):
            if tid in live or tid in self.captured:
                continue
            if t - t0 > horizon:
                del self.last_auth_state[tid]
                continue
            pred = np.asarray(pos) + np.asarray(vel) * (t - t0)
            for th in threats:
                if th["track"] not in self.authorised and th["level"] in ("SUSPECT", "THREAT", "VERIFY") \
                        and np.linalg.norm(np.asarray(th["pos"]) - pred) < gate:
                    self.authorised.add(th["track"])
                    self.inherited[th["track"]] = tid
                    del self.last_auth_state[tid]
                    break

    def tasks(self, threats):
        """Task set for the friendly swarm:
        COVER   overwatch of the site + patrol of configured blind-spot points (mobile sentinel tier)
        OBSERVE multi-angle verification: an uncertain track gets `verify_views` drones placed at
                angularly separated viewpoints; suspect/threat tracks keep `track_views` observers
        INTERCEPT only for tracks the human operator has authorised"""
        sw = self.cfg.get("swarm", {})
        verify_views = int(sw.get("verify_views", 1))
        track_views = int(sw.get("track_views", 1))
        # priorities: intercept > observe suspect/threat > site overwatch > patrol of blind spots
        #             > verification of low-score tracks (e.g. probable birds) ~ score-weighted
        # patrol points are listed in order of importance (p0 = most critical blind spot)
        tasks = [{"id": "cover:site", "kind": "COVER", "target": self.cfg["zones"]["cover_point"],
                  "urgency": 0.2, "priority": 1.42}]
        for i, pp in enumerate(sw.get("patrol_points", [])):
            tasks.append({"id": f"cover:p{i}", "kind": "COVER", "target": pp, "urgency": 0.0,
                          "priority": 1.5 - 0.1 * i})
        live = {th["track"] for th in threats}
        self.authorised = {a for a in self.authorised if a in live or a in self.last_auth_state}
        for th in threats:
            if th["track"] in self.captured or th.get("identity"):
                continue
            if th["level"] in ("VERIFY", "SUSPECT", "THREAT"):
                views = verify_views if th["level"] == "VERIFY" else track_views
                # VERIFY outranks blind-spot patrol only once the track is reasonably threatening
                base = 2.0 if th["level"] != "VERIFY" else 0.5 + 1.2 * th["score"]
                for k in range(views):
                    tasks.append({"id": f"observe:{th['track']}:{k}", "kind": "OBSERVE", "track": th["track"],
                                  "target": th["pos"], "vel": th["vel"], "slot": k, "views": views,
                                  "urgency": th["score"] - 0.01 * k,
                                  "priority": base + th["score"] - 0.3 * k})   # 2nd view ranks lower
            if th["track"] in self.divert_auth and th["track"] not in self.authorised \
                    and th["level"] in ("SUSPECT", "THREAT", "VERIFY"):
                tasks.append({"id": f"divert:{th['track']}", "kind": "DIVERT", "track": th["track"],
                              "target": th["pos"], "vel": th["vel"], "urgency": 0.8 + th["score"],
                              "priority": 3.0 + th["score"]})
            if th["track"] in self.authorised and th["level"] in ("SUSPECT", "THREAT", "VERIFY") \
                    and self.authority != "monitor_only":
                gate_ok, gate_why = self._engagement_gate(th)
                tasks.append({"id": f"intercept:{th['track']}", "kind": "INTERCEPT", "track": th["track"],
                              "target": th["pos"], "vel": th["vel"], "authorised": True,
                              "urgency": 1.0 + th["score"], "safe": gate_ok, "hold_reason": gate_why, "priority": 4.0 + th["score"]})
        return tasks

    def authorise_divert(self, track_id):
        self.divert_auth.add(track_id)

    def step(self, agents, threats, t=0.0):
        self._carry_authorisation(t, threats)
        pos = {a["name"]: a["pos"] for a in agents}
        self._agent_pos = pos
        thpos = {th["track"]: th["pos"] for th in threats}
        dt = 0.5 if self._t_last is None else max(0.0, t - self._t_last)
        self._t_last = t
        for agent, task in self.assignments.items():          # time a diverter spends on scene
            if task.get("kind") == "DIVERT" and agent in pos and task["track"] in thpos and \
                    np.linalg.norm(np.asarray(pos[agent]) - np.asarray(thpos[task["track"]])) < 40.0:
                self.divert_onscene[task["track"]] = self.divert_onscene.get(task["track"], 0.0) + dt
        self.t = t
        tasks = self.tasks(threats)
        current = {a: tk["id"] for a, tk in self.assignments.items()}
        phase = self.choreo.phase_at(t) if self.choreo.enabled else None
        ch = self.cfg.get("choreography", {})
        brk = float(ch.get("break_on_drone_belief", 0.5))

        def drone_belief(th):
            f = th.get("fused") or {}
            return float((f.get("summary") or f).get("bel_drone", 0.0))
        # break formation on the first credible unidentified DRONE track (not birds), or any SUSPECT/THREAT
        hot = any(not th.get("identity") and th["track"] not in self.captured and
                  (th["level"] in ("SUSPECT", "THREAT") or (th["level"] == "VERIFY" and drone_belief(th) >= brk))
                  for th in threats) or \
            any(a in {th["track"] for th in threats} and a not in self.captured for a in self.authorised)
        # hysteresis: stay in mission mode until the threat is resolved or quiet for hold_s seconds
        if hot:
            self.hot_until = t + float(ch.get("mission_hold_s", 25.0))
        busy = hot or t < getattr(self, "hot_until", -1.0)
        form = phase is not None and not busy
        if form and not self.formation_mode:
            self.resume_t = t                                   # regroup: layered re-join
        self.formation_mode = form
        if form:
            flyers = set(self.choreo.members)
            if phase["formation"] == "land" and self.choreo.land_all:
                flyers |= {a["name"] for a in agents}
            fixed = {a["name"]: {"id": f"formation:{phase['name']}", "kind": "FORMATION", "phase": phase["name"],
                                 "resume_t": self.resume_t} for a in agents if a["name"] in flyers}
            rest = [a for a in agents if a["name"] not in flyers]
            self.assignments = dict(C.allocate(rest, [tk for tk in tasks if tk["kind"] == "INTERCEPT"], current))
            self.assignments.update(fixed)
        else:
            self.assignments = C.allocate(agents, tasks, current)
        self._gate_notes(t, tasks)
        if self.recovering:
            rv = self.recovering
            ap = pos.get(rv["agent"])
            if ap is not None and math.hypot(ap[0] - rv["target"][0], ap[1] - rv["target"][1]) < 10.0:
                self.notes.append({"t": t, "type": "target_recovered", "track": rv["track"], "at": rv["target"][:2]})
                self.recovered.add(rv["track"])
                self.recovering = None
            else:
                self.assignments[rv["agent"]] = {"id": "recover", "kind": "RECOVER", "target": rv["target"]}
        self.engaging.clear()
        self.engaging.update({a: tk["track"] for a, tk in self.assignments.items()
                              if tk["kind"] in ("INTERCEPT", "DIVERT")})
        return self.assignments

    def _observe_viewpoint(self, task, sw):
        """Occlusion-aware viewpoint: the preferred multi-angle slot first, then candidates
        rotated around the target and closer/higher, finally overhead (a street canyon is
        always visible from above). Returns the first viewpoint with clear line of sight."""
        obstacles = self.cfg.get("obstacles", [])
        min_alt = sw.get("min_alt", 0.0)
        tgt = task["target"]
        slot, views = task.get("slot", 0), task.get("views", 1)
        standoff = sw.get("standoff", 60.0)
        cands = []
        if obstacles:
            # trail the target from above/behind along its track: keeps line of sight in street
            # canyons and needs little repositioning (slot k trails further back/higher)
            v = np.asarray(task.get("vel", [0, 0, 0])[:2], float)
            vh = v / np.linalg.norm(v) if np.linalg.norm(v) > 0.5 else np.zeros(2)
            back = 25.0 + 20.0 * slot
            cands.append([tgt[0] - vh[0] * back, tgt[1] - vh[1] * back, max(min_alt + 10.0 * slot, tgt[2] + 30.0)])
        for so in (standoff, standoff * 0.5):
            for rot in range(0, 12):
                pt = C.observe_point(tgt, self.sensor_positions, standoff=so, slot=slot, views=views)
                ang = math.radians(30 * rot) * (1 if rot % 2 else -1) * ((rot + 1) // 2) / max(rot, 1) \
                    if rot else 0.0
                dx, dy = pt[0] - tgt[0], pt[1] - tgt[1]
                c, s = math.cos(ang), math.sin(ang)
                cand = [tgt[0] + c * dx - s * dy, tgt[1] + s * dx + c * dy, max(pt[2], min_alt)]
                cands.append(cand)
        cands.append([tgt[0], tgt[1], max(min_alt, tgt[2] + 35.0)])        # overhead
        if not obstacles:
            return cands[0]
        for cand in cands:
            if S.line_of_sight(cand, tgt, obstacles) and \
                    not any(S.segment_hits_box(cand, [cand[0], cand[1], cand[2] - 0.1], o) for o in obstacles):
                return cand
        return cands[-1]

    def _path_blocked(self, a, b, margin=8.0):
        """Does the straight segment a->b pass through a building (expanded by margin)?"""
        for o in self.cfg.get("obstacles", []):
            grown = {"center": o["center"], "yaw": o.get("yaw", 0.0),
                     "size": [o["size"][0] + 2 * margin, o["size"][1] + 2 * margin, o["size"][2] + margin]}
            if S.segment_hits_box(a, b, grown):
                return True
        return False

    def _ambush_point(self, agent_pos, task, speed, horizon=90.0):
        """Earliest point on the target's predicted path that the interceptor can reach in time
        along an unobstructed straight line (e.g. the exit of a street canyon). Flying low to it
        avoids slow descents from roof height into a narrow street."""
        p0 = np.asarray(task["target"], float)
        v = np.asarray(task["vel"], float)
        if np.linalg.norm(v[:2]) < 1.0:
            return None
        a = np.asarray(agent_pos, float)
        asset = np.asarray(self.cfg["zones"]["asset_pos"][:2], float)
        for k in np.arange(2.0, horizon, 1.0):
            q = p0 + v * k
            if float(np.dot(q[:2] - asset, v[:2])) >= 0.0:
                break                      # beyond the asset the target stops: never wait for it there
            if q[2] < 2.0:
                q[2] = p0[2]
            reach = np.linalg.norm(q - a) / max(speed, 1.0)
            if reach <= k + 2.0 and not self._path_blocked(a, q) and not self._inside_obstacle(q):
                return [float(q[0]), float(q[1]), float(q[2] + 0.5)]
        return None

    def _engagement_gate(self, th):
        """Pre-engagement safety checks (flight safety, target control, controlled conditions).
        Returns (ok, reason). Not ok -> the interceptor shadows the target and holds fire."""
        sf = self.safety
        if not sf:
            return True, ""
        p = np.asarray(th["pos"], float)
        ta = sf.get("trial_area")
        if ta and math.hypot(p[0] - ta["center"][0], p[1] - ta["center"][1]) > ta["radius"]:
            return False, "target outside the controlled trial area"
        buf = float(sf.get("building_buffer_m", 15.0))
        for o in self.cfg.get("obstacles", []):
            if S.point_in_box([p[0], p[1], o["center"][2]], o, margin=buf):
                return False, f"debris footprint over a building ({o['name']})"
        sep = float(sf.get("min_friendly_sep_m", 25.0))
        for name, pos in self._agent_pos.items():
            if "intercept" in name:
                continue
            if np.linalg.norm(np.asarray(pos) - p) < sep:
                return False, f"friendly drone {name} too close to the target"
        if self.visibility < float(sf.get("min_visibility_m", 300.0)):
            return False, f"visibility {self.visibility:.0f} m below the safe limit"
        return True, ""

    def _gate_notes(self, t, tasks):
        for tk in tasks:
            if tk["kind"] != "INTERCEPT":
                continue
            prev = self.gate_state.get(tk["track"])
            cur = (tk["safe"], tk["hold_reason"])
            if prev != cur:
                if not tk["safe"]:
                    self.notes.append({"t": t, "type": "safety_hold", "track": tk["track"], "reason": tk["hold_reason"]})
                elif prev is not None:
                    self.notes.append({"t": t, "type": "safety_clear", "track": tk["track"]})
                self.gate_state[tk["track"]] = cur

    def _detour(self, a, goal, margin=12.0):
        """Fly around buildings: if the straight path to the goal crosses a building, head for the
        side waypoint (left or right of that building, clear of it) that keeps both legs clear."""
        if not self.cfg.get("obstacles") or not self._path_blocked(a, goal, margin=margin):
            return goal
        a3, g3 = np.asarray(a, float), np.asarray(goal, float)
        best = None
        for o in self.cfg["obstacles"]:
            grown = {"center": o["center"], "yaw": o.get("yaw", 0.0),
                     "size": [o["size"][0] + 2 * margin, o["size"][1] + 2 * margin, o["size"][2] + margin]}
            if not S.segment_hits_box(a3.tolist(), g3.tolist(), grown):
                continue
            c = np.asarray(o["center"][:2], float)
            d = (g3 - a3)[:2]
            n = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9)
            R = 0.5 * math.hypot(o["size"][0], o["size"][1]) + margin + 15.0
            for sgn in (1.0, -1.0):
                w = np.r_[c + sgn * n * R, max(a3[2], g3[2])]
                if self._path_blocked(a3, w, margin=margin * 0.5):
                    continue
                cost = np.linalg.norm(w - a3) + np.linalg.norm(g3 - w)
                if best is None or cost < best[0]:
                    best = (cost, w)
        return best[1].round(2).tolist() if best is not None else goal

    def _inside_obstacle(self, q, margin=6.0):
        for o in self.cfg.get("obstacles", []):
            loc = S.to_box_frame(q, o)
            sz = o["size"]
            if abs(loc[0]) <= sz[0] / 2 + margin and abs(loc[1]) <= sz[1] / 2 + margin and loc[2] <= sz[2] / 2 + margin:
                return True
        return False

    def setpoint(self, agent_name, agent_pos, task):
        v = self.cfg["vehicles"][agent_name]
        if task is None:
            return list(v["station"])
        if task["kind"] == "FORMATION":
            sp = self.choreo.setpoint(agent_name, self.t, task.get("resume_t"))
            if sp is None:
                return list(v["station"])
            return self._detour(agent_pos, sp)
        if task["kind"] == "COVER":
            return list(task["target"])
        if task["kind"] == "OBSERVE":
            sw = self.cfg.get("swarm", {})
            return self._observe_viewpoint(task, sw)
        if task["kind"] == "DIVERT":                 # shadow the intruder 15 m off its side, same height
            tgt, vel = np.asarray(task["target"], float), np.asarray(task["vel"], float)
            side = np.array([-vel[1], vel[0], 0.0])
            side = side / np.linalg.norm(side) * 15.0 if np.linalg.norm(side) > 0.5 else np.array([15.0, 0, 0])
            return (tgt + side + np.array([0, 0, 3.0])).tolist()
        if task["kind"] == "RECOVER":                # carry the netted drone to the recovery area
            return self._detour(agent_pos, list(task["target"]))
        if task["kind"] == "INTERCEPT" and not task.get("safe", True):
            # safety gate holds fire: shadow the target 35 m behind and 12 m above, keep it in view
            tgt, vel = np.asarray(task["target"], float), np.asarray(task["vel"], float)
            sp = np.linalg.norm(vel[:2])
            back = -vel[:2] / sp * 35.0 if sp > 1.0 else np.array([0.0, -35.0])
            return self._detour(agent_pos, [tgt[0] + back[0], tgt[1] + back[1], tgt[2] + 12.0])
        if task["kind"] == "INTERCEPT":
            lock = task.get("terminal_lock")      # onboard-camera relative fix (terminal phase)
            if lock is not None:
                # tail approach: come in from behind and match the target's velocity, so the net is
                # fired at a low closing speed (net success falls sharply with closing speed)
                tp, tv = np.asarray(lock["pos"], float), np.asarray(lock["vel"], float)
                sp = np.linalg.norm(tv[:2])
                if sp > 1.0:
                    behind = tp - np.r_[tv[:2] / sp * 2.0, 0.0] + tv * 0.5
                    behind[2] = tp[2] + 0.5
                    return behind.tolist()
                return C.intercept_point(agent_pos, lock["pos"], lock["vel"], v.get("speed", 12.0),
                                         alt_offset=0.5)
            pt = C.intercept_point(agent_pos, task["target"], task["vel"], v.get("speed", 12.0))
            if not self._path_blocked(agent_pos, pt):
                return pt
            amb = self._ambush_point(agent_pos, task, v.get("speed", 12.0))
            if amb is not None:
                return amb                        # wait low where the target leaves the buildings
            safe = self.cfg.get("swarm", {}).get("safe_alt", 0.0)
            pt[2] = max(pt[2], safe)              # otherwise transit above the roofs
            return pt
        return list(v["station"])
