"""Export one detected scene (cut-in / hard braking / pedestrian crossing) to OpenSCENARIO + OpenDRIVE and run esmini.

The ego of the simulation is one of the actors of the event (subject or other), NOT necessarily the dataset ego.
Every other actor near the ego is replayed from the cleaned log (FollowTrajectoryAction, absolute timing).

Usage (from d:\\TestDatasets):
    python -m scenario_probe.esmini_export --dataset sind                       # default scene of the dataset, opens viewer
    python -m scenario_probe.esmini_export --dataset av2 --event hard_braking   # another hard-coded scene
    python -m scenario_probe.esmini_export --dataset amit --ego other           # use the other actor of the event as ego
    python -m scenario_probe.esmini_export --dataset sind --headless            # no window: run + replay-error check only
    python -m scenario_probe.esmini_export --dataset sind --pause               # viewer starts paused (Space = play/pause)
The viewer runs in real time; --headless runs with a fixed 0.05 s step (decoupled from real time).
Output: processed/esmini/<dataset>_<event>/scene.xosc, scene.xodr, replay_error.json
"""
import argparse, json, re, shutil, subprocess, sys
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from .maps import LANE_READERS, write_xodr, vrud_xodr, ground_plane
from . import uit_map

ROOT = Path(__file__).resolve().parents[1]
ESMINI = ROOT / "tools" / "esmini_pkg" / "esmini-demo" / "bin" / "esmini.exe"
MODELS = ROOT / "tools" / "esmini_pkg" / "esmini-demo" / "resources" / "models"

# One fixed scene per (dataset, event). Chosen from processed/<dataset>/events.csv and checked visually.
#   ego="subject": the vehicle that is cut in on / brakes / has the pedestrian crossing in front of it
#   ego="other"  : the cutter / the follower behind the braking vehicle
SCENES = {
    "sind": {
        "pedestrian_crossing": dict(log="Tianjin/8_2_1", subject="364", other="P40", f_key=7091, ego="subject"),
        "cut_in": dict(log="Changchun/changchun_pudong_507_009", subject="1157", other="1140", f_key=13359, ego="subject"),
        "hard_braking": dict(log="Changchun/changchun_pudong_507_009", subject="271", other="273", f_key=2879, ego="other"),
    },
    "amit": {
        "cut_in": dict(log="A01-03", subject="397", other="1772", f_key=8232, ego="subject"),
        "hard_braking": dict(log="A01-04", subject="1288", other="1286", f_key=3924, ego="other"),
        "pedestrian_crossing": dict(log="A01-04", subject="1069", other="1096", f_key=2672, ego="subject"),
    },
    "av2": {
        # the dataset's own ego ('AV') is the cutter here; the simulation ego is the car being cut in on
        "cut_in": dict(log="1d11810c-dc7c-400e-aaab-413edf8019c9", subject="120111", other="AV", f_key=63, ego="subject"),
        "hard_braking": dict(log="1c97623d-0e1a-429d-91c2-3185317e15a6", subject="185130", other="185131", f_key=98, ego="other"),
        "pedestrian_crossing": dict(log="0f39ee95-034d-47c0-89aa-2b88e7a30c27", subject="43319", other="43418", f_key=33, ego="subject"),
    },
    "vrud": {
        # low-speed urban village: no cut-in / hard braking at the default thresholds; this crossing is also labelled
        # CROSSING + NEAR_COLLISION in VRUD's own Scenarios/ extraction
        "pedestrian_crossing": dict(log="site19/DJI_20240919094118_0004_V", subject="114", other="75", f_key=179, ego="subject"),
        # cut-in (lane-free definition 2026-11-26): motorbike merges in front of a car
        "cut_in": dict(log="site22/DJI_20240719182258_0004_V", subject="22", other="410", f_key=808, ego="subject"),
        # one of only 2 hard brakings in VRUD; no follower behind
        "hard_braking": dict(log="site22/DJI_20240719094030_0003_V", subject="333", other=None, f_key=1606, ego="subject"),
    },
    "cityartery": {
        # 1 Hz source upsampled to 10 Hz; no lane map in the data -> flat ground plane
        "cut_in": dict(log="ssh_data_20240605_2", subject="927", other="920", f_key=3036, ego="subject"),
        "hard_braking": dict(log="ssh_data_20240605_1", subject="1887", other="1885", f_key=8245, ego="other"),
        "pedestrian_crossing": dict(log="ssh_data_20240605_2", subject="350", other="345", f_key=1106, ego="subject"),
    },
    "uit": {
        # UIT-ADrone test clip DJI_0141: trajectories built by scenario_probe.uit; road map hand-digitised on the
        # clip's reference image (scenario_probe.uit_map). Clips without a digitised site map -> flat ground plane
        "cut_in": dict(log="DJI_0141_0_2700", subject="646", other="627", f_key=677, ego="subject"),
        "hard_braking": dict(log="DJI_0141_0_2700", subject="750", other=None, f_key=756, ego="subject"),
        "pedestrian_crossing": dict(log="DJI_0141_0_2700", subject="809", other="794", f_key=801, ego="subject"),
    },
}
DEFAULT_EVENT = {"sind": "pedestrian_crossing", "amit": "cut_in", "av2": "cut_in", "vrud": "pedestrian_crossing",
                 "cityartery": "cut_in", "uit": "cut_in"}

PRE, POST, RADIUS = 60, 60, 50.0          # frames before/after the key frame (drone logs), actor radius around ego (m)
MODEL = {"car": "car_white", "truck": "truck_yellow", "bus": "bus_blue", "motorcycle": "mc", "tricycle": "mc",
         "bicycle": "cyclist", "pedestrian": "walkman"}
CATEGORY = {"car": "car", "truck": "truck", "bus": "bus", "motorcycle": "motorbike", "tricycle": "motorbike", "bicycle": "bicycle"}
REAR_AXLE = {"car": 0.28, "truck": 0.30, "bus": 0.30, "motorcycle": 0.25, "tricycle": 0.25, "bicycle": 0.20}  # x-offset/length
HEIGHT = {"car": 1.5, "truck": 3.0, "bus": 3.2, "motorcycle": 1.5, "tricycle": 1.6, "bicycle": 1.7, "pedestrian": 1.8}
HIDE = (-5000.0, -5000.0)                  # parking spot for actors that are not (yet / any more) in the log


def load_scene(ds, spec):
    t = pq.read_table(ROOT / "processed" / ds / "tracks_clean.parquet", filters=[("log_id", "==", spec["log"])]).to_pandas()
    t = t[~t.type.isin(["static", "unknown"])]
    ego_id = spec[spec["ego"]]
    ego = t[t.aid == ego_id].sort_values("f")
    if ego.empty:
        raise SystemExit(f"ego actor {ego_id} not found in {spec['log']}")
    if ds == "av2":
        f0, f1 = int(t.f.min()), int(t.f.max())
    else:
        f0, f1 = max(spec["f_key"] - PRE, int(ego.f.min())), min(spec["f_key"] + POST, int(ego.f.max()))
    w = t[(t.f >= f0) & (t.f <= f1)]
    e = ego[(ego.f >= f0) & (ego.f <= f1)].set_index("f")[["x", "y"]]
    j = w.join(e, on="f", rsuffix="_ego")
    d = np.hypot(j.x - j.x_ego, j.y - j.y_ego)
    near = set(j[d < RADIUS].aid) | {spec["subject"]} | ({spec["other"]} if spec.get("other") else set())
    return w[w.aid.isin(near)].sort_values(["aid", "f"]), ego_id, f0, f1


def _pos(parent, x, y, h):
    p = ET.SubElement(parent, "Position")
    ET.SubElement(p, "WorldPosition", x=f"{x:.3f}", y=f"{y:.3f}", z="0", h=f"{h:.4f}")


def _time_trigger(parent, tag, t, name):
    tr = ET.SubElement(parent, tag)
    cg = ET.SubElement(tr, "ConditionGroup")
    c = ET.SubElement(cg, "Condition", name=name, delay="0", conditionEdge="none")
    bv = ET.SubElement(c, "ByValueCondition")
    ET.SubElement(bv, "SimulationTimeCondition", value=f"{t:.3f}", rule="greaterThan")


def write_xosc(w, ego_id, f0, f1, origin, xodr, path, title):
    ox, oy = origin
    T = (f1 - f0) * 0.1
    root = ET.Element("OpenSCENARIO")
    ET.SubElement(root, "FileHeader", revMajor="1", revMinor="3", date=pd.Timestamp.now().isoformat(timespec="seconds"),
                  description=title, author="ScenarioMiner scenario_probe")
    ET.SubElement(root, "ParameterDeclarations")
    ET.SubElement(root, "CatalogLocations")
    rn = ET.SubElement(root, "RoadNetwork")
    ET.SubElement(rn, "LogicFile", filepath=str(xodr))
    ents = ET.SubElement(root, "Entities")
    actors = [ego_id] + sorted(a for a in w.aid.unique() if a != ego_id)
    names, meta = {}, {}
    for k, aid in enumerate(actors):
        g = w[w.aid == aid]
        typ, L, W = g.type.iloc[0], float(g.length.iloc[0]), float(g.width.iloc[0])
        name = f"Ego_{typ}_{aid}" if aid == ego_id else f"{typ}_{aid}"
        names[aid] = name
        so = ET.SubElement(ents, "ScenarioObject", name=name)
        model = MODEL.get(typ, "car_white")
        if aid == ego_id and typ == "car":
            model = "car_red"
        if typ == "pedestrian":
            obj = ET.SubElement(so, "Pedestrian", name=name, model="walkman", mass="80", pedestrianCategory="pedestrian",
                                model3d=str(MODELS / f"{model}.osgb"))
            off = 0.0
        else:
            obj = ET.SubElement(so, "Vehicle", name=name, vehicleCategory=CATEGORY.get(typ, "car"),
                                model3d=str(MODELS / f"{model}.osgb"))
            off = REAR_AXLE.get(typ, 0.28) * L
        meta[aid] = dict(off=off, typ=typ)
        ET.SubElement(obj, "ParameterDeclarations")
        if typ != "pedestrian":
            ET.SubElement(obj, "Performance", maxSpeed="70", maxAcceleration="20", maxDeceleration="20")
        bb = ET.SubElement(obj, "BoundingBox")
        ET.SubElement(bb, "Center", x=f"{off:.3f}", y="0", z=f"{HEIGHT.get(typ, 1.5) / 2:.2f}")
        ET.SubElement(bb, "Dimensions", width=f"{W:.2f}", length=f"{L:.2f}", height=f"{HEIGHT.get(typ, 1.5):.2f}")
        if typ != "pedestrian":
            ax = ET.SubElement(obj, "Axles")
            ET.SubElement(ax, "FrontAxle", maxSteering="0.6", wheelDiameter="0.6", trackWidth=f"{W * 0.8:.2f}",
                          positionX=f"{L * 0.6:.2f}", positionZ="0.3")
            ET.SubElement(ax, "RearAxle", maxSteering="0", wheelDiameter="0.6", trackWidth=f"{W * 0.8:.2f}",
                          positionX="0", positionZ="0.3")
        ET.SubElement(obj, "Properties")

    sb = ET.SubElement(root, "Storyboard")
    init = ET.SubElement(ET.SubElement(sb, "Init"), "Actions")
    story = ET.SubElement(sb, "Story", name="log_replay")
    act = ET.SubElement(story, "Act", name="replay")
    for k, aid in enumerate(actors):
        g = w[w.aid == aid].sort_values("f")
        off = meta[aid]["off"]
        # data = box centre; esmini reference point = rear axle (model origin)
        rx = g.x.values - ox - off * np.cos(g.yaw.values)
        ry = g.y.values - oy - off * np.sin(g.yaw.values)
        h = np.unwrap(g.yaw.values)
        t = (g.f.values - f0) * 0.1
        t_first, t_last = t[0], t[-1]
        hx, hy = HIDE[0] - 15 * k, HIDE[1]
        pr = ET.SubElement(init, "Private", entityRef=names[aid])
        tp = ET.SubElement(ET.SubElement(pr, "PrivateAction"), "TeleportAction")
        if t_first <= 0.05:
            _pos(tp, rx[0], ry[0], h[0])
        else:
            _pos(tp, hx, hy, 0)
        mg = ET.SubElement(act, "ManeuverGroup", maximumExecutionCount="1", name=f"mg_{names[aid]}")
        ET.SubElement(ET.SubElement(mg, "Actors", selectTriggeringEntities="false"), "EntityRef", entityRef=names[aid])
        man = ET.SubElement(mg, "Maneuver", name=f"m_{names[aid]}")
        ev = ET.SubElement(man, "Event", name=f"follow_{names[aid]}", priority="override")
        a = ET.SubElement(ev, "Action", name=f"traj_{names[aid]}")
        fta = ET.SubElement(ET.SubElement(ET.SubElement(a, "PrivateAction"), "RoutingAction"), "FollowTrajectoryAction")
        tr = ET.SubElement(fta, "Trajectory", name=f"log_{names[aid]}", closed="false")
        ET.SubElement(tr, "ParameterDeclarations")
        pl = ET.SubElement(ET.SubElement(tr, "Shape"), "Polyline")
        for i in range(len(t)):
            vx = ET.SubElement(pl, "Vertex", time=f"{t[i]:.2f}")
            _pos(vx, rx[i], ry[i], h[i])
        ET.SubElement(ET.SubElement(fta, "TimeReference"), "Timing", domainAbsoluteRelative="absolute", scale="1", offset="0")
        ET.SubElement(fta, "TrajectoryFollowingMode", followingMode="position")
        _time_trigger(ev, "StartTrigger", max(t_first - 0.05, 0.0) if t_first > 0.05 else 0.0, f"t_start_{names[aid]}")
        if t_last < T - 0.05:                                   # actor leaves the log before the end -> hide it
            ev2 = ET.SubElement(man, "Event", name=f"leave_{names[aid]}", priority="override")
            a2 = ET.SubElement(ev2, "Action", name=f"hide_{names[aid]}")
            _pos(ET.SubElement(ET.SubElement(a2, "PrivateAction"), "TeleportAction"), hx, hy, 0)
            # esmini keeps the last speed after a trajectory ends -> stop the hidden actor
            a3 = ET.SubElement(ev2, "Action", name=f"stop_{names[aid]}")
            sa = ET.SubElement(ET.SubElement(ET.SubElement(a3, "PrivateAction"), "LongitudinalAction"), "SpeedAction")
            ET.SubElement(sa, "SpeedActionDynamics", dynamicsShape="step", value="0", dynamicsDimension="time")
            ET.SubElement(ET.SubElement(sa, "SpeedActionTarget"), "AbsoluteTargetSpeed", value="0")
            _time_trigger(ev2, "StartTrigger", t_last + 0.05, f"t_leave_{names[aid]}")
    _time_trigger(act, "StartTrigger", 0.0, "act_start")
    _time_trigger(sb, "StopTrigger", T, "end_of_log")
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    return names, meta


def replay_error(csv_path, w, names, meta, f0, origin):
    """compare esmini's simulated positions with the log (box centres)"""
    # esmini --csv_logger: a few info lines, then a wide table: Index, TimeStamp, then one block of columns per entity
    lines = open(csv_path, encoding="utf-8", errors="replace").read().splitlines()
    hi = next(i for i, l in enumerate(lines) if l.startswith("Index"))
    head = [c.strip() for c in lines[hi].split(",")]
    blk = next(i for i, c in enumerate(head[3:], 3) if c.startswith("#2 ")) - 2
    col = {re.sub(r"^#1 | \[.*\]$", "", c): i - 2 for i, c in enumerate(head[2:2 + blk], 2)}
    rows = []
    for l in lines[hi + 1:]:
        p = [x.strip() for x in l.split(",")]
        if len(p) < 2 + blk:
            continue
        t = float(p[1])
        for k in range((len(p) - 2) // blk):
            b = 2 + k * blk
            rows.append((t, p[b + col["Entity_Name"]], float(p[b + col["World_Position_X"]]),
                         float(p[b + col["World_Position_Y"]]), float(p[b + col["World_Heading_Angle"]])))
    s = pd.DataFrame(rows, columns=["time", "name", "x", "y", "h"])
    tcol, ncol, xcol, ycol, hcol = "time", "name", "x", "y", "h"
    out = {}
    for aid, name in names.items():
        sim = s[s[ncol].astype(str).str.strip() == name].sort_values(tcol)
        g = w[w.aid == aid].sort_values("f")
        tt = (g.f.values - f0) * 0.1
        if sim.empty:
            continue
        m = (tt > 0.15) & (tt < sim[tcol].max() - 0.15)          # skip the first/last step (trigger latency)
        if not m.any():
            continue
        sx = np.interp(tt[m], sim[tcol], sim[xcol]); sy = np.interp(tt[m], sim[tcol], sim[ycol])
        sh = np.interp(tt[m], sim[tcol], np.unwrap(sim[hcol])) if hcol else np.unwrap(g.yaw.values[m])
        off = meta[aid]["off"]
        cx, cy = sx + off * np.cos(sh) + origin[0], sy + off * np.sin(sh) + origin[1]
        err = np.hypot(cx - g.x.values[m], cy - g.y.values[m])
        out[name] = dict(mean_m=round(float(err.mean()), 3), max_m=round(float(err.max()), 3), n=int(m.sum()))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=list(SCENES))
    ap.add_argument("--event", choices=["cut_in", "hard_braking", "pedestrian_crossing"])
    ap.add_argument("--ego", choices=["subject", "other"], help="override which actor of the event is the ego")
    ap.add_argument("--headless", action="store_true", help="no viewer; run esmini and report replay error")
    ap.add_argument("--no-run", action="store_true", help="only write .xosc/.xodr")
    ap.add_argument("--pause", action="store_true", help="viewer starts paused at t=0; press Space to run")
    ap.add_argument("--camera", default="top", help="esmini camera mode: top, orbit, driver, flex, ...")
    a = ap.parse_args()
    ev = a.event or DEFAULT_EVENT[a.dataset]
    if ev not in SCENES[a.dataset]:
        raise SystemExit(f"no hard-coded {ev} scene for {a.dataset}; available: {', '.join(SCENES[a.dataset])}")
    spec = dict(SCENES[a.dataset][ev])
    if a.ego:
        spec["ego"] = a.ego
    if spec["ego"] == "other" and ev == "pedestrian_crossing":
        raise SystemExit("the 'other' actor of a pedestrian crossing is the pedestrian; ego must be a vehicle")
    w, ego_id, f0, f1 = load_scene(a.dataset, spec)
    ego0 = w[(w.aid == ego_id)].sort_values("f").iloc[0]
    out = ROOT / "processed" / "esmini" / (f"{a.dataset}_{ev}" + (f"_ego-{a.ego}" if a.ego else ""))
    out.mkdir(parents=True, exist_ok=True)
    if a.dataset == "vrud":
        # use the dataset's own surveyed OpenDRIVE map unchanged -> keep the tracks in its coordinate frame
        origin = (0.0, 0.0)
        src = vrud_xodr(ROOT, spec["log"])
        shutil.copyfile(src, out / "scene.xodr")
        n_roads = open(src, encoding="utf-8", errors="replace").read().count("<road ")
    elif a.dataset == "uit" and uit_map.site_of(spec["log"]):
        origin = (round(float(ego0.x), 1), round(float(ego0.y), 1))
        n_roads = uit_map.write_site_xodr(uit_map.site_of(spec["log"]), out / "scene.xodr", origin)
    else:
        origin = (round(float(ego0.x), 1), round(float(ego0.y), 1))       # local origin keeps coordinates small
        lanes = LANE_READERS[a.dataset](ROOT, spec["log"]) if a.dataset in LANE_READERS else ground_plane(w.x.values, w.y.values)
        xs, ys = w.x.values - origin[0], w.y.values - origin[1]
        pad = 40
        n_roads = write_xodr(lanes, out / "scene.xodr", origin, (xs.min() - pad, ys.min() - pad, xs.max() + pad, ys.max() + pad),
                             name=f"{a.dataset}_{ev}")
    title = (f"{a.dataset} {ev} | log {spec['log']} | subject {spec['subject']} other {spec['other']} | "
             f"ego = {spec['ego']} ({ego_id}) | frames {f0}-{f1}")
    names, meta = write_xosc(w, ego_id, f0, f1, origin, (out / "scene.xodr").resolve(), out / "scene.xosc", title)
    print(title)
    print(f"  actors: {len(names)}  roads: {n_roads}  duration: {(f1 - f0) * 0.1:.1f} s")
    print(f"  {out / 'scene.xosc'}")
    if a.no_run:
        return
    if not ESMINI.exists():
        raise SystemExit(f"esmini not found at {ESMINI}")
    csv = out / "sim_log.csv"
    cmd = [str(ESMINI), "--osc", str(out / "scene.xosc"), "--csv_logger", str(csv), "--logfile_path", str(out / "esmini_log.txt")]
    if a.headless:
        # fixed step = decoupled from real time (runs as fast as possible): right for the replay-error check
        cmd += ["--headless", "--fixed_timestep", "0.05"]
    else:
        # viewer: real time (no --fixed_timestep, otherwise a 12 s scene finishes in ~1-2 s and the window closes).
        # No console output: a click in the PowerShell window (QuickEdit selection) blocks any process writing to
        # it, which froze esmini mid-scene. Messages still go to esmini_log.txt.
        cmd += ["--window", "60", "60", "1400", "800", "--camera_mode", a.camera, "--trail_mode", "1", "--disable_stdout"]
        if a.pause:
            cmd += ["--pause"]
    print("  running:", " ".join(f'"{c}"' if " " in c else c for c in cmd))
    if a.headless:
        r = subprocess.run(cmd, capture_output=True, text=True)
    else:
        print("  viewer open - Space: play/pause, Esc: quit (log: esmini_log.txt)")
        r = run_viewer_with_watchdog(cmd)
    if r.returncode != 0:
        print(f"  esmini exit code {r.returncode}; see {out / 'esmini_log.txt'}")
        if a.headless:
            print((r.stdout or "")[-1500:], (r.stderr or "")[-1500:])
        sys.exit(r.returncode)
    if csv.exists():
        err = replay_error(csv, w, names, meta, f0, origin)
        json.dump(dict(scene=title, actors=err), open(out / "replay_error.json", "w"), indent=1)
        ego_name = names[ego_id]
        allm = [v["mean_m"] for v in err.values()]
        print(f"  replay error (box centre, sim vs log): ego mean {err.get(ego_name, {}).get('mean_m')} m, "
              f"all actors mean {np.mean(allm):.3f} m, worst actor max {max(v['max_m'] for v in err.values()):.3f} m "
              f"({len(err)}/{len(names)} actors compared)")


VIEWER_ATTEMPTS = 5          # viewer launches before giving up
HUNG_GRACE_S = 1.0           # extra wait after Windows reports the window hung (IsHungAppWindow needs ~5 s itself)


def _hung_window(pid):
    """True if a visible top-level window of process `pid` is 'Not Responding' (Windows IsHungAppWindow).
    None if the process has no visible window yet / not on Windows."""
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes
    user32 = ctypes.windll.user32
    found = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def cb(hwnd, _):
        p = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(p))
        if p.value == pid and user32.IsWindowVisible(hwnd):
            found.append(hwnd)
        return True

    user32.EnumWindows(cb, 0)
    if not found:
        return None
    return any(user32.IsHungAppWindow(h) for h in found)


def run_viewer_with_watchdog(cmd):
    """Run the esmini viewer; if its window stops responding, kill and relaunch it (up to VIEWER_ATTEMPTS).

    Why: on this machine (Intel UHD, OpenGL driver 01/2022) the esmini viewer randomly deadlocks right after the
    window opens (CPU 0 %, window 'Not Responding'; headless runs never hang -> graphics driver, not the scenario).
    The hang is detected from the WINDOW state, not from simulation time, so pausing with Space is never killed."""
    import time
    for attempt in range(1, VIEWER_ATTEMPTS + 1):
        p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        hung_since = None
        while p.poll() is None:
            time.sleep(0.5)
            if _hung_window(p.pid):
                hung_since = hung_since or time.time()
                if time.time() - hung_since >= HUNG_GRACE_S:
                    p.kill()
                    p.wait()
                    print(f"  viewer stopped responding (graphics driver hang) - restarting ({attempt}/{VIEWER_ATTEMPTS})")
                    break
            else:
                hung_since = None
        else:
            return subprocess.CompletedProcess(cmd, p.returncode)
    print("  viewer kept hanging; use --headless, or update the Intel graphics driver")
    return subprocess.CompletedProcess(cmd, 1)


if __name__ == "__main__":
    main()
