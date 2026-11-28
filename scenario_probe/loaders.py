"""Dataset loaders -> canonical long table, one DataFrame per log (scene).

Canonical columns:
  log_id, track_id (str), type (canonical), raw_type, f (int frame @10 Hz), x, y (m),
  yaw (rad, NaN if unknown), v_raw (m/s, NaN if unknown), length, width (m, NaN if unknown), is_ego (bool)
"""
import json, random
from pathlib import Path
import numpy as np
import pandas as pd

AV2_TYPES = {"vehicle": "car", "bus": "bus", "motorcyclist": "motorcycle", "cyclist": "bicycle",
             "pedestrian": "pedestrian", "riderless_bicycle": "static", "static": "static",
             "background": "static", "construction": "static", "unknown": "unknown"}
SIND_TYPES = {"car": "car", "truck": "truck", "bus": "bus", "motorcycle": "motorcycle", "bicycle": "bicycle",
              "tricycle": "tricycle", "pedestrian": "pedestrian"}
# AMIT class codes are not documented in the files we have; mapping inferred from size/speed (see Dataset_Analysis.md)
AMIT_TYPES = {"c": "car", "t": "car", "m": "motorcycle", "p": "pedestrian", "b": "bus", "u": "bicycle", "h": "unknown"}

COLS = ["log_id", "track_id", "type", "raw_type", "f", "x", "y", "yaw", "v_raw", "length", "width", "is_ego"]


def load_av2(root, limit=None, seed=0):
    import pyarrow.parquet as pq
    dirs = sorted(p for p in (Path(root) / "AV2 Motion").iterdir() if p.is_dir())
    if limit:
        random.seed(seed)
        dirs = sorted(random.sample(dirs, min(limit, len(dirs))))
    for d in dirs:
        t = pq.read_table(d / f"scenario_{d.name}.parquet").to_pandas()
        out = pd.DataFrame({
            "log_id": d.name, "track_id": t.track_id.astype(str), "type": t.object_type.map(AV2_TYPES).fillna("unknown"),
            "raw_type": t.object_type, "f": t.timestep.astype(int), "x": t.position_x, "y": t.position_y,
            "yaw": t.heading, "v_raw": np.hypot(t.velocity_x, t.velocity_y), "length": np.nan, "width": np.nan,
            "is_ego": t.track_id == "AV"})
        yield d.name, out[COLS]


def _sind_recs(root):
    return sorted((Path(root) / "SinD" / "Data").glob("*/*/"))


def load_sind(root, limit=None, seed=0):
    recs = _sind_recs(root)
    for rec in recs[:limit] if limit else recs:
        yield _sind_one(rec)


def _sind_one(rec):
    log = f"{rec.parent.name}/{rec.name}"
    v = pd.read_csv(rec / "Veh_smoothed_tracks.csv")
    vv = pd.DataFrame({"log_id": log, "track_id": v.track_id.astype(str), "type": v.agent_type.map(SIND_TYPES).fillna("unknown"),
                       "raw_type": v.agent_type, "f": v.frame_id.astype(int), "x": v.x, "y": v.y, "yaw": v.heading_rad,
                       "v_raw": np.hypot(v.vx, v.vy), "length": v.length, "width": v.width, "is_ego": False})
    p = pd.read_csv(rec / "Ped_smoothed_tracks.csv")
    pp = pd.DataFrame({"log_id": log, "track_id": p.track_id.astype(str), "type": "pedestrian", "raw_type": p.agent_type,
                       "f": p.frame_id.astype(int), "x": p.x, "y": p.y, "yaw": np.nan, "v_raw": np.hypot(p.vx, p.vy),
                       "length": np.nan, "width": np.nan, "is_ego": False})
    return log, pd.concat([vv, pp], ignore_index=True)[COLS]


def _amit_files(root):
    return sorted((Path(root) / "AMIT").rglob("*_TRJ.csv"))


def load_amit(root, limit=None, seed=0):
    files = _amit_files(root)
    for f in files[:limit] if limit else files:
        yield _amit_one(f)


def _amit_one(f):
    """AMIT coordinates are image metres: X = u*GSD (right), Y = v*GSD (DOWN, like image rows). Used as-is in a
    y-up frame the scene is mirrored (right-hand traffic looks left-hand) -> y is negated here (and in
    maps.lanes_amit / imglanes for the line markings and the background image)."""
    d = pd.read_csv(f)
    typ = d["class"].map(AMIT_TYPES).fillna("unknown")
    yaw = np.arctan2(-(d["Front Y"] - d["Rear Y"]), d["Front X"] - d["Rear X"])
    out = pd.DataFrame({"log_id": f.stem.replace("_TRJ", ""), "track_id": d["Vehicle ID"].astype(str), "type": typ,
                        "raw_type": d["class"], "f": d["Frame"].astype(int),
                        "x": (d["Front X"] + d["Rear X"]) / 2, "y": -(d["Front Y"] + d["Rear Y"]) / 2,
                        "yaw": np.where(typ == "pedestrian", np.nan, yaw), "v_raw": d["Speed"],
                        "length": d["Length"], "width": d["Width"], "is_ego": False})
    return out.log_id.iloc[0], out[COLS]


VRUD_TYPES = {0: "car", 1: "truck", 2: "bus", 3: "pedestrian", 4: "bicycle", 5: "tricycle", 6: "motorcycle"}


def vrud_recordings(root):
    """all VRUD *_STD_TRK.csv, interleaved across sites so that a --limit subset covers every site"""
    by_site = {}
    for p in sorted((Path(root) / "VRUD").glob("site*/site*/output/*/*/Tracksfiles/*_STD_TRK.csv")):
        by_site.setdefault(p.parents[4].name, []).append(p)
    out, i = [], 0
    while any(i < len(v) for v in by_site.values()):
        out += [v[i] for v in by_site.values() if i < len(v)]
        i += 1
    return out


def load_vrud(root, limit=None, seed=0):
    """VRUD STD_TRK: 30 fps -> every 3rd frame (10 Hz); heading is a compass bearing in degrees (0 = +y, 90 = +x,
    clockwise) -> yaw = radians(90 - heading); column 'width' is the length along the heading, 'height' the width;
    class only in *_STD_TRK_META.csv."""
    recs = vrud_recordings(root)
    for p in recs[:limit] if limit else recs:
        yield _vrud_one(p)


def _vrud_log_id(p):
    return f"{p.parents[4].name}/{p.parents[1].name}"


def _vrud_one(p):
    site = p.parents[4].name
    d = pd.read_csv(p, usecols=["id", "frame", "x", "y", "width", "height", "heading", "lonVelocity", "latVelocity"])
    d = d[d.frame % 3 == 0]
    meta = pd.read_csv(str(p).replace("_STD_TRK.csv", "_STD_TRK_META.csv"), usecols=["id", "class"])
    d = d.merge(meta, on="id", how="left")
    log = f"{site}/{p.parents[1].name}"
    out = pd.DataFrame({"log_id": log, "track_id": d.id.astype(str), "type": d["class"].map(VRUD_TYPES).fillna("unknown"),
                        "raw_type": d["class"], "f": (d.frame // 3).astype(int), "x": d.x, "y": d.y,
                        "yaw": np.radians(90.0 - d.heading), "v_raw": np.hypot(d.lonVelocity, d.latVelocity),
                        "length": d.width, "width": d.height, "is_ego": False})
    out["yaw"] = (out.yaw + np.pi) % (2 * np.pi) - np.pi
    return log, out[COLS]


CITY_TYPES = {"Car": "car", "Motorcycle": "motorcycle", "Pedestrian": "pedestrian", "Bicycle": "bicycle",
              "Bus": "bus", "Medium Vehicle": "truck", "Heavy Vehicle": "truck", "Tuk-Tuk": "tricycle"}


def load_cityartery(root, limit=None, seed=0):
    """CityArtery 'Processed Data': long table at ~1 Hz in SUMO metres (x_sumo, y_sumo); 'Time [s]-new' is continuous
    over the 3 consecutive video segments (vedio-id) of a file; 'Track ID-new' identifies a track across segments.
    Upsampled to 10 Hz with shape-preserving PCHIP, never across gaps > 2.5 s. No heading / size in the data.
    The 'Intersection_trajectory' folder is NOT used: its files are byte-identical across intersections at the
    source (verified against Mendeley SHA-256) and Intersection1_6.csv is malformed."""
    files = _city_files(root)
    for f in files[:limit] if limit else files:
        yield _city_one(f)


def _city_files(root):
    return sorted((Path(root) / "CityArtery" / "CityArtery" / "Dataset" / "Processed Data").glob("ssh_data_*.csv"))


def _city_one(f):
    from scipy.interpolate import PchipInterpolator
    d = pd.read_csv(f, skipinitialspace=True)
    d.columns = [c.strip() for c in d.columns]
    d["Type"] = d["Type"].astype(str).str.strip()
    rows = []
    for tid, g in d.groupby("Track ID-new"):
        g = g.sort_values("Time [s]-new").drop_duplicates("Time [s]-new")
        t = g["Time [s]-new"].values
        if len(t) < 2:
            continue
        cuts = np.nonzero(np.diff(t) > 2.5)[0] + 1
        for idx in np.split(np.arange(len(t)), cuts):
            if len(idx) < 2:
                continue
            ts = t[idx]
            grid = np.arange(np.ceil(ts[0] * 10), np.floor(ts[-1] * 10) + 1).astype(int)
            if len(grid) < 2:
                continue
            tg = grid / 10.0
            x = PchipInterpolator(ts, g.x_sumo.values[idx])(tg)
            y = PchipInterpolator(ts, g.y_sumo.values[idx])(tg)
            v = np.interp(tg, ts, g["Speed [km/h]"].values[idx] / 3.6)
            rows.append(pd.DataFrame({"track_id": str(tid), "raw_type": g.Type.iloc[0], "f": grid, "x": x, "y": y, "v_raw": v}))
    out = pd.concat(rows, ignore_index=True)
    out["log_id"] = f.stem
    out["type"] = out.raw_type.map(CITY_TYPES).fillna("unknown")
    out["yaw"], out["length"], out["width"], out["is_ego"] = np.nan, np.nan, np.nan, False
    return f.stem, out[COLS]


# --- VNTraffic (Vehicle_Tracking, Zenodo 10.5281/zenodo.18195750): oblique CCTV video, MOT pixel boxes only ---------
VNT_W, VNT_H = 1920, 1080
VNT_HFOV_DEG = 70.0          # ASSUMPTION: typical traffic-camera horizontal field of view (no calibration published)
VNT_OBJ_H = 1.55             # ASSUMPTION: median height (m) of cars and motorbike+rider, used to scale the ground plane


def vnt_calibration(gt):
    """Single-view metrology without published calibration:
       for objects standing on a flat road, box height h ~= (v_bottom - v_horizon) * H_obj / H_cam  (small tilt)
       -> robust line fit h = k (v_b - v_h) over all untruncated boxes gives v_horizon and H_cam = H_obj / k.
       Focal length from an assumed field of view. Returns dict(f, cx, cy, v_h, pitch, h_cam)."""
    b = gt[(gt.x > 2) & (gt.y > 2) & (gt.x + gt.w < VNT_W - 2) & (gt.y + gt.h < VNT_H - 2)]
    vb, h = (b.y + b.h).values.astype(float), b.h.values.astype(float)
    # robust fit: iterate least squares on the central 60% of residuals (trucks/buses and occlusions are outliers)
    keep = np.ones(len(vb), bool)
    for _ in range(5):
        k, c = np.polyfit(vb[keep], h[keep], 1)
        r = h - (k * vb + c)
        lo, hi = np.percentile(r[keep], [20, 80])
        keep = (r >= lo) & (r <= hi)
    v_h = -c / k
    f = (VNT_W / 2) / np.tan(np.radians(VNT_HFOV_DEG / 2))
    cx, cy = VNT_W / 2, VNT_H / 2
    pitch = np.arctan2(cy - v_h, f)
    return dict(f=f, cx=cx, cy=cy, v_h=float(v_h), pitch=float(pitch), h_cam=float(VNT_OBJ_H / k), k=float(k))


def vnt_ground(u, v, cal):
    """pixel -> ground plane (metres): x to the right, y forward (away from the camera), camera at origin"""
    f, th = cal["f"], cal["pitch"]
    cxr, cyr = (u - cal["cx"]) / f, (v - cal["cy"]) / f
    dy = cyr * np.cos(th) + np.sin(th)            # downward component of the ray
    dz = -cyr * np.sin(th) + np.cos(th)           # forward component
    t = np.where(dy > 1e-6, cal["h_cam"] / np.maximum(dy, 1e-6), np.nan)
    return t * cxr, t * dz


def load_vntraffic(root, limit=None, seed=0):
    """VNTraffic: 30 fps -> 10 Hz; ground point = bottom-centre of the box, projected with vnt_calibration();
    boxes touching the image border are dropped (their bottom edge is not the ground contact).
    Class (not annotated) inferred: metric box height >= 2.4 m -> 'truck' (truck or bus); moving tracks seen from the
    side -> implied length with a motorbike width (<= 2.9 m -> motorcycle, else car); stationary / head-on tracks ->
    metric width <= 1.3 m or box taller than wide -> motorcycle, else car (~80-85 % agreement with a visual check of
    one frame). Pedestrians are NOT annotated in this dataset."""
    d = Path(root) / "Vehicle_Tracking" / "VNTraffic"
    gt = pd.read_csv(d / "VNTraffic_GroundTruth.txt", header=None, usecols=range(6), names=["frame", "id", "x", "y", "w", "h"])
    gt = gt.drop_duplicates(["frame", "id"])
    cal = vnt_calibration(gt)
    g = gt[(gt.frame % 3 == 0) & (gt.x > 2) & (gt.y > 2) & (gt.x + gt.w < VNT_W - 2) & (gt.y + gt.h < VNT_H - 2)].copy()
    u, vb = (g.x + g.w / 2).values, (g.y + g.h).values
    X, Y = vnt_ground(u, vb, cal)
    scale = cal["h_cam"] / np.maximum(vb - cal["v_h"], 1.0)        # metres per pixel at that image row
    g["X"], g["Y"], g["Hm"], g["Wm"] = X, Y, g.h * scale, g.w * scale
    g = g[np.isfinite(g.X) & (g.Y > 0) & (g.Y < 120)].sort_values(["id", "frame"])
    cmap = {}
    for tid, h in g.groupby("id"):
        # the box width seen by the camera ~ L|sin(phi)| + W|cos(phi)|, phi = heading relative to the viewing ray.
        # Test two hypotheses (car W=1.8 m, motorbike W=0.75 m) and keep the one whose implied length is plausible.
        upright = np.median(h.h / h.w) >= 0.9          # rider on a motorbike: box taller than wide
        if len(h) < 3:
            cmap[tid] = "motorcycle" if (np.median(h.Wm) <= 1.3 or upright) else "car"
            continue
        hx, hy = h.X.rolling(5, center=True, min_periods=1).mean().values, h.Y.rolling(5, center=True, min_periods=1).mean().values
        head = np.arctan2(np.gradient(hy), np.gradient(hx))
        ray = np.arctan2(hy, hx)
        s, c = np.abs(np.sin(head - ray)), np.abs(np.cos(head - ray))
        moving = np.hypot(np.gradient(hx), np.gradient(hy)) > 0.05
        Hm, Wm = np.median(h.Hm), h.Wm.values
        if Hm >= 2.4:
            cmap[tid] = "truck"                           # large vehicle (truck or bus: not separable from box size)
            continue
        side = moving & (s > 0.6)
        if side.sum() >= 3:
            L_moto = np.median((Wm[side] - 0.75 * c[side]) / s[side])
            cmap[tid] = "motorcycle" if L_moto <= 2.9 else "car"
        else:                                             # (almost) stationary or seen head-on: size + aspect ratio
            cmap[tid] = "motorcycle" if (np.median(Wm) <= 1.3 or upright) else "car"
    out = pd.DataFrame({"log_id": "VNTraffic", "track_id": g.id.astype(str), "type": g.id.map(cmap),
                        "raw_type": "inferred", "f": (g.frame // 3).astype(int), "x": g.X, "y": g.Y, "yaw": np.nan,
                        "v_raw": np.nan, "length": np.nan, "width": np.nan, "is_ego": False})
    load_vntraffic.calibration = cal
    yield "VNTraffic", out[COLS]


def load_uit(root, limit=None, seed=0):
    """UIT-ADrone: trajectories are NOT in the dataset (COCO boxes only); they are built per clip by
    `python -m scenario_probe.uit` (tracking + camera-motion compensation + scale from car size, see uit.py)
    into processed/uit_prep/<video>_<f0>_<f1>.parquet, already in canonical columns at 10 Hz."""
    files = _uit_files(root)
    for p in files[:limit] if limit else files:
        yield _uit_one(p)


def _uit_files(root):
    return sorted(p for p in (Path(root) / "processed" / "uit_prep").glob("*.parquet")
                  if not p.stem.endswith("_pixel_tracks") and p.stem not in ("boxes", "zip_index"))


def _uit_one(p):
    return p.stem, pd.read_parquet(p)[COLS]


LOADERS = {"av2": load_av2, "sind": load_sind, "amit": load_amit, "vrud": load_vrud,
           "cityartery": load_cityartery, "uit": load_uit}
# VNTraffic (load_vntraffic) is no longer part of the pipeline: 17 s of video only (decision 2026-11-26)


def log_index(name, root):
    """[(log_id, thunk)] without reading any data: thunk() -> (log_id, canonical DataFrame) for that one log.
    Lets a resumable job skip finished logs without loading them."""
    from functools import partial
    if name == "sind":
        return [(f"{r.parent.name}/{r.name}", partial(_sind_one, r)) for r in _sind_recs(root)]
    if name == "amit":
        return [(f.stem.replace("_TRJ", ""), partial(_amit_one, f)) for f in _amit_files(root)]
    if name == "vrud":
        return [(_vrud_log_id(p), partial(_vrud_one, p)) for p in vrud_recordings(root)]
    if name == "cityartery":
        return [(f.stem, partial(_city_one, f)) for f in _city_files(root)]
    if name == "uit":
        return [(p.stem, partial(_uit_one, p)) for p in _uit_files(root)]
    raise ValueError(f"no per-log index for {name}")
