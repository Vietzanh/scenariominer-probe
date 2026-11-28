"""Preprocess the workspace datasets into ScenarioMiner (P-055) input = Argoverse-2 Motion scenario layout.

ScenarioMiner's RealPipeline (apps/api/scenariominer/pipeline_core/detect.py) reads one directory per scene:
    <root>/<sid>/scenario_<sid>.parquet       AV2 columns, 110 frames (timestep 0..109) @ 10 Hz
    <root>/<sid>/log_map_archive_<sid>.json   AV2 map: lane_segments + pedestrian_crossings (+ drivable_areas)
This module writes exactly that, plus `map_<sid>.xodr` (OpenDRIVE in the same world coordinates) in every scene:
    scenariominer/<dataset>/<sid>/{scenario_<sid>.parquet, log_map_archive_<sid>.json, map_<sid>.xodr}
    scenariominer/<dataset>/{manifest.csv, summary.json, _maps/, _state/, _cache/}

Per log (recording): load -> QA (qa.clean_log, same cleaning as run.py) -> lane map for the log / site -> cut into
11 s windows (stride 8 s by default: 3 s overlap = the 1.5 s edge ScenarioMiner ignores at each end) -> one scene per
window. Windows with no moving road user are skipped.

Map per dataset (see lanemap.py):
    sind        Lanelet2 .osm of the city (crosswalk lanelets -> pedestrian_crossings)
    vrud        surveyed .xodr of the site (copied as-is into every scene; lanes rebuilt with esmini odrplot)
    uit         digitised site map (uit_map.SITES) for its reference clip, otherwise as amit (background = median of
                the clip's stabilised frames)
    amit        NO lane map in the data but a top-down background image -> lanes / crosswalks from the painted
                markings (imglanes.py), unpainted areas from the trajectories; .xodr generated
    cityartery  NO lane map, no imagery -> lanes inferred from the trajectories, .xodr generated
A source map that covers < MIN_COVERAGE of the moving-vehicle points is replaced by the inferred one.
AV2 is already in this format: `--dataset av2` only validates it (ScenarioMiner reads `AV2 Motion/` directly).

Resume: work is committed per scene (written to a temp dir, then renamed) and per log (_state/<log>.json written last).
Re-running the same command skips finished logs without reading them and, inside an interrupted log, skips the
scenes already written. QA output and the map are cached (_cache/, _maps/) so an interrupted log does not redo them.

    python -m scenario_probe.sm_prep --dataset sind amit vrud ...  |  --dataset all
    python -m scenario_probe.sm_prep --status
"""
import argparse
import json
import os
import re
import shutil
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from . import lanemap as LM
from .common import MOTOR, NON_AGENT, PED

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "scenariominer"          # workspace root (moved out of processed/ on 2026-11-26)
DATASETS = ["sind", "amit", "uit", "cityartery", "vrud"]       # order of `--dataset all` (+ av2)
N_FRAMES, HIST = 110, 50                                                    # AV2: 11 s @ 10 Hz, 5 s observed
MIN_COVERAGE = 0.6
SM_TYPE = {"car": "vehicle", "truck": "vehicle", "tricycle": "vehicle", "bus": "bus", "motorcycle": "motorcyclist",
           "bicycle": "cyclist", "pedestrian": "pedestrian", "static": "static", "unknown": "unknown"}
CITY = {"sind": lambda log: log.split("/")[0], "vrud": lambda log: log.split("/")[0],
        "amit": lambda log: log.split("-")[0], "cityartery": lambda log: "Dongguan",
        "uit": lambda log: "VN-roundabout"}
FORMAT_VERSION = 1
warnings.filterwarnings("ignore", category=FutureWarning)      # pandas downcasting notice from qa._fill


def safe(s):
    return re.sub(r"[^A-Za-z0-9]+", "-", s).strip("-")


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ------------------------------------------------------------------ map per log / site
def map_key(ds, log_id):
    if ds in ("sind", "vrud"):
        return safe(log_id.split("/")[0])
    if ds == "uit":
        from .uit_map import site_of
        return safe(site_of(log_id) or log_id)
    return safe(log_id)


def _uit_site_source(log_id, maps_dir):
    from . import uit_map
    site = uit_map.site_of(log_id)
    if site is None:
        return None
    xodr = maps_dir / f"{safe(site)}.source.xodr"
    if not xodr.exists():
        uit_map.write_site_xodr(site, xodr)
    s = uit_map.scale_of(uit_map.SITES[site]["ref_log"])
    cross = []
    for e in uit_map.SITES[site]["elements"]:
        if e["kind"] == "rect" and e["type"] == "sidewalk":
            (u0, u1), (v0, v1) = e["u"], e["v"]
            if (u1 - u0) >= (v1 - v0):
                e1, e2 = [(u0, v0), (u1, v0)], [(u0, v1), (u1, v1)]
            else:
                e1, e2 = [(u0, v0), (u0, v1)], [(u1, v0), (u1, v1)]
            cross.append(tuple(np.array([(u * s, -v * s) for u, v in e]) for e in (e1, e2)))
    return LM.lanes_xodr(xodr), cross, xodr, f"uit_map.SITES[{site}] (digitised)"


IMAGE_MAPS = ("amit", "uit")        # nadir drone imagery: lanes from painted markings (imglanes), fused with inference


def _image_map(ds, log_id, P, H, T, maps_dir, meta):
    """lanes + crosswalks from the painted markings of the empty-road image; traffic the image lanes do not cover
    (junction box, roundabout, unpainted roads) gets trajectory-inferred lanes (lanemap.infer_lanes)."""
    import cv2
    from . import imglanes as IL
    img, s = IL.amit_background(log_id) if ds == "amit" else IL.uit_background(log_id)
    key = map_key(ds, log_id)
    cv2.imwrite(str(maps_dir / f"{key}.background.jpg"), img)
    to_pix = lambda x, y: (np.asarray(x) / s, -np.asarray(y) / s)         # noqa: E731  (x = u*s, y = -v*s)
    to_world = lambda u, v: (np.asarray(u) * s, -np.asarray(v) * s)       # noqa: E731
    lanes_img, cross, dbg = IL.extract(img, s, to_pix, to_world, P, H)
    LM.orient_by_traffic(lanes_img, P, H)
    used = [ln for ln in lanes_img if LM.coverage([ln], P) * len(P) >= 10]  # no traffic -> direction unknown: drop
    IL.overlay(img, used, cross, dbg, to_pix, maps_dir / f"{key}.lanes.jpg")
    inside = LM._inside_mask(used, P) if used else np.zeros(len(P), bool)
    inferred, ncor = LM.infer_lanes(P[~inside], H[~inside], T[~inside]) if (~inside).sum() > 50 else ([], 0)
    lanes = used + inferred
    LM.topology(lanes)
    meta.update(source="image markings (imglanes) + trajectory inference where unpainted",
                image_scale_m_per_px=s, n_lanes_image=len(used), n_lanes_image_kerb=sum(l.get("source") == "image_kerb" for l in used),
                n_lanes_image_dropped_no_traffic=len(lanes_img) - len(used), n_lines=dbg["n_lines"],
                n_lines_across_traffic=dbg["n_lines_across_traffic"], image_coverage=round(float(inside.mean()), 3),
                n_lanes_inferred=len(inferred), n_corridors=ncor,
                n_lanes=len(lanes), n_crossings=len(cross), coverage=round(LM.coverage(lanes, P), 3),
                n_with_neighbor=int(sum(ln["left_nb"] is not None or ln["right_nb"] is not None for ln in lanes)),
                xodr="generated (one road per lane, maps.write_xodr)",
                debug_images=[f"{key}.background.jpg", f"{key}.lanes.jpg"])
    return LM.to_av2_json(lanes, cross), meta, None


def build_map(ds, log_id, clean, maps_dir):
    """-> (AV2 map dict, meta dict, path of a source .xodr to copy into scenes or None)"""
    from .maps import SIND_OSM, vrud_xodr
    P, H, T = LM.traffic_points(clean)
    src, xodr_src, lanes, cross = None, None, None, []
    if ds == "sind":
        city = log_id.split("/")[0]
        osm = ROOT / "SinD" / "Data" / city / SIND_OSM[city]
        lanes, cross = LM.lanes_lanelet2(osm)
        src = f"Lanelet2 {osm.name}"
    elif ds == "vrud":
        xodr_src = vrud_xodr(ROOT, log_id)
        lanes, src = LM.lanes_xodr(xodr_src), f"OpenDRIVE {xodr_src.name} (VRUD)"
    elif ds == "uit":
        r = _uit_site_source(log_id, maps_dir)
        if r:
            lanes, cross, xodr_src, src = r
    meta = dict(dataset=ds, map_key=map_key(ds, log_id), built_from_log=log_id, n_traffic_points=int(len(P)))
    if lanes is None and ds in IMAGE_MAPS:
        return _image_map(ds, log_id, P, H, T, maps_dir, meta)
    if lanes is not None:
        meta["source"] = src
        meta["n_reversed_by_traffic"] = LM.orient_by_traffic(lanes, P, H)
        cov = LM.coverage(lanes, P)
        meta["source_coverage"] = round(cov, 3)
        if len(P) and cov < MIN_COVERAGE:
            meta["note"] = f"source map covers only {cov:.0%} of moving-vehicle points -> replaced by inferred lanes"
            lanes, xodr_src = None, None
    if lanes is None:
        lanes, ncor = LM.infer_lanes(P, H, T)
        meta["source"] = "inferred from trajectories (virtual lanes, see lanemap.infer_lanes)"
        meta["n_corridors"] = ncor
    LM.topology(lanes)
    meta.update(n_lanes=len(lanes), n_crossings=len(cross), coverage=round(LM.coverage(lanes, P), 3),
                n_with_neighbor=int(sum(ln["left_nb"] is not None or ln["right_nb"] is not None for ln in lanes)),
                xodr="copied from source" if xodr_src else "generated (one road per lane, maps.write_xodr)")
    return LM.to_av2_json(lanes, cross), meta, xodr_src


def get_map(ds, log_id, clean, maps_dir):
    key = map_key(ds, log_id)
    jp, mp_, xp = maps_dir / f"{key}.json", maps_dir / f"{key}.meta.json", maps_dir / f"{key}.xodr"
    if jp.exists() and mp_.exists():
        meta = json.load(open(mp_, encoding="utf-8"))
        return json.load(open(jp, encoding="utf-8")), meta, (xp if meta.get("xodr_copied") else None)
    t0 = time.time()
    m, meta, xsrc = build_map(ds, log_id, clean, maps_dir)
    if xsrc is not None:
        shutil.copyfile(xsrc, str(xp) + ".part")
        os.replace(str(xp) + ".part", xp)
        meta["xodr_copied"] = True
    else:
        LM.map_to_xodr(m, str(xp) + ".part", name=key)       # full map, for inspection
        os.replace(str(xp) + ".part", xp)
    meta["build_s"] = round(time.time() - t0, 1)
    LM.save_json(m, jp)
    LM.save_json(meta, mp_)                                    # written last = map complete
    log(f"  map {key}: {meta['source']} | {meta['n_lanes']} lanes, {meta['n_crossings']} crosswalks, "
        f"coverage {meta['coverage']:.0%}, {meta['build_s']} s")
    return m, meta, (xp if xsrc is not None else None)


# ------------------------------------------------------------------ windows -> scenes
def windows(fmin, fmax, stride):
    if fmax - fmin + 1 <= N_FRAMES:
        return [fmin]
    st = list(range(fmin, fmax - N_FRAMES + 2, stride))
    if st[-1] + N_FRAMES - 1 < fmax - 30:                     # tail not covered by >= 3 s -> one window aligned to the end
        st.append(fmax - N_FRAMES + 1)
    return st


def scene_table(w, sid, city, f0):
    """window rows of a cleaned log -> AV2 scenario table (None if nothing moves)"""
    n = w.groupby("aid").f.transform("size")
    w = w[n >= 3]
    if w.empty:
        return None, None
    g = w.groupby("aid")
    st = pd.DataFrame(dict(n=g.size(), typ=g.type.first(), vmax=g.v.max(), parked=g.parked.first(),
                           has49=g.f.apply(lambda s: (s - f0 == HIST - 1).any()), dist=g.v.sum() * 0.1))
    motor = st.typ.isin(MOTOR)
    moving = (motor & ~st.parked & (st.vmax > 1.0)) | ((st.typ == PED) & (st.vmax > 0.5)) | \
        ((st.typ == "bicycle") & (st.vmax > 1.0))
    if not moving.any():
        return None, None
    cand = st[motor & ~st.parked]
    cand = cand if len(cand) else st[moving]
    cand = cand.assign(score=cand.has49 * 1e6 + cand.n * 1e3 + cand.dist)
    focal = str(cand.score.idxmax())
    cat = np.where(st.typ.isin(NON_AGENT) | (st.n < 10), 0, np.where(st.n >= 50, 2, 1))
    cat = pd.Series(cat, index=st.index)
    cat[focal] = 3
    tid = w.aid.astype(str).replace({"AV": "AV_"})
    df = pd.DataFrame({
        "observed": (w.f - f0) < HIST,
        "track_id": tid.values,
        "object_type": w.type.map(SM_TYPE).fillna("unknown").values,
        "object_category": w.aid.map(cat).astype("int64").values,
        "timestep": (w.f - f0).astype("int64").values,
        "position_x": w.x.astype(float).values, "position_y": w.y.astype(float).values,
        "heading": w.yaw.astype(float).values,
        "velocity_x": w.vx.astype(float).values, "velocity_y": w.vy.astype(float).values,
        "scenario_id": sid,
        "start_timestamp": float(f0) * 1e8, "end_timestamp": float(f0 + N_FRAMES - 1) * 1e8,
        "num_timestamps": np.int64(N_FRAMES),
        "focal_track_id": focal if focal != "AV" else "AV_",
        "city": city,
        # extra columns (ignored by ScenarioMiner): provenance and the QA result
        "length": w.length.astype(float).values, "width": w.width.astype(float).values,
        "canonical_type": w.type.values, "source_type": w.raw_type.astype(str).values,
        "source_track_id": w.track_id.astype(str).values, "source_frame": w.f.astype("int64").values,
        "qa_ok": w.ok.astype(bool).values, "parked": w.parked.astype(bool).values,
    }).sort_values(["track_id", "timestep"], ignore_index=True)
    info = dict(n_tracks=int(len(st)), n_motor=int(motor.sum()), n_moving=int(moving.sum()),
                n_ped=int((st.typ == PED).sum()), n_moto=int((st.typ == "motorcycle").sum()), focal=focal)
    return df, info


def write_scene(ds_out, sid, df, m, bbox, xodr_src):
    final = ds_out / sid
    tmp = ds_out / f".tmp_{sid}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    df.to_parquet(tmp / f"scenario_{sid}.parquet", index=False)
    mc = LM.crop_map(m, bbox)
    with open(tmp / f"log_map_archive_{sid}.json", "w", encoding="utf-8") as f:
        json.dump(mc, f, separators=(",", ":"))
    if xodr_src is not None:
        shutil.copyfile(xodr_src, tmp / f"map_{sid}.xodr")
    else:
        LM.map_to_xodr(mc, str(tmp / f"map_{sid}.xodr"), name=sid)
    os.replace(tmp, final)                                    # atomic: a scene dir either exists complete or not at all
    return len(mc["lane_segments"]), len(mc["pedestrian_crossings"])


def process_log(ds, log_id, thunk, ds_out, stride, keep_cache):
    from .qa import clean_log
    sl = safe(log_id)
    state = ds_out / "_state" / f"{sl}.json"
    if state.exists():
        return "skip"
    t0 = time.time()
    cache = ds_out / "_cache" / f"{sl}.parquet"
    if cache.exists():
        clean = pd.read_parquet(cache)
        log(f"  {log_id}: QA cache {len(clean):,} rows")
    else:
        _, raw = thunk()
        clean, _ = clean_log(raw)
        del raw
        clean.to_parquet(str(cache) + ".part", index=False)
        os.replace(str(cache) + ".part", cache)
        log(f"  {log_id}: load + QA {len(clean):,} rows, {clean.aid.nunique():,} actors ({time.time() - t0:.0f} s)")
    m, meta, xodr_src = get_map(ds, log_id, clean, ds_out / "_maps")
    city = f"{ds}:{CITY[ds](log_id)}"
    scale_info = None
    if ds == "uit":                                           # clip scale: measured from cars or borrowed (uit.fallback_scale)
        pj = ROOT / "processed" / "uit_prep" / f"{log_id}_prep.json"
        if pj.exists():
            r = json.load(open(pj))
            scale_info = dict(scale_source=r.get("scale_source", "clip"), scale_m_per_px=r.get("scale_m_per_px"))
    fs = clean.f.to_numpy()
    starts = windows(int(fs.min()), int(fs.max()), stride)
    order = np.argsort(fs, kind="stable")
    fs_sorted = fs[order]
    rows, skipped, done_before = [], 0, 0
    for k, f0 in enumerate(starts):
        sid = f"{ds}_{sl}_{f0:06d}"
        a, b = np.searchsorted(fs_sorted, [f0, f0 + N_FRAMES])
        w = clean.iloc[order[a:b]]
        if (ds_out / sid).exists():
            done_before += 1
            df, info = scene_table(w, sid, city, f0)          # recompute the manifest row only (cheap)
            rows.append(dict(scene_id=sid, log_id=log_id, f0=f0, **(info or {})))
            continue
        df, info = scene_table(w, sid, city, f0)
        if df is None:
            skipped += 1
            continue
        if scale_info:                                        # UIT: how the m/px scale was obtained
            df["scale_source"] = scale_info["scale_source"]
            df["scale_m_per_px"] = scale_info["scale_m_per_px"]
            info = dict(info, **scale_info)
        bbox = (df.position_x.min() - 25, df.position_y.min() - 25, df.position_x.max() + 25, df.position_y.max() + 25)
        nl, nc = write_scene(ds_out, sid, df, m, bbox, xodr_src)
        rows.append(dict(scene_id=sid, log_id=log_id, f0=f0, **info, n_lanes=nl, n_crossings=nc))
        if (k + 1) % 50 == 0:
            log(f"    {log_id}: {k + 1}/{len(starts)} windows")
    st = dict(log_id=log_id, n_windows=len(starts), n_scenes=len(rows), n_skipped_empty=skipped,
              resumed_scenes=done_before, map_key=meta["map_key"], map_source=meta["source"],
              seconds=round(time.time() - t0, 1), stride=stride, format_version=FORMAT_VERSION, scenes=rows)
    LM.save_json(st, state)                                   # written last = log complete
    if not keep_cache:
        cache.unlink(missing_ok=True)
    log(f"  {log_id}: {len(rows)} scenes ({skipped} empty windows skipped, {done_before} already there) "
        f"in {st['seconds']} s")
    return "done"


def write_manifest(ds_out, ds, n_logs_total):
    states = [json.load(open(p, encoding="utf-8")) for p in sorted((ds_out / "_state").glob("*.json"))]
    rows = [dict(r, map_key=s["map_key"]) for s in states for r in s["scenes"]]
    if rows:
        pd.DataFrame(rows).to_csv(ds_out / "manifest.csv", index=False)
    maps = {p.name[:-10]: json.load(open(p, encoding="utf-8")) for p in sorted((ds_out / "_maps").glob("*.meta.json"))}
    summ = dict(dataset=ds, logs_done=len(states), logs_total=n_logs_total, scenes=len(rows),
                complete=len(states) == n_logs_total, frames_per_scene=N_FRAMES, hz=10,
                stride=states[0]["stride"] if states else None, maps=maps,
                scenariominer_usage="set AV2_DATA_ROOT to the parent of this folder and dataset_path to "
                                    f"'{ds}' (RealPipeline.resolve_scene_root) or point the loader here directly")
    LM.save_json(summ, ds_out / "summary.json")
    return summ


def run_dataset(ds, stride, limit_logs, keep_cache):
    from .loaders import log_index
    ds_out = OUT / ds
    for sub in ("_state", "_cache", "_maps"):
        (ds_out / sub).mkdir(parents=True, exist_ok=True)
    for t in ds_out.glob(".tmp_*"):                           # leftovers of an interrupted scene write
        shutil.rmtree(t, ignore_errors=True)
    idx = log_index(ds, ROOT)
    todo = idx[:limit_logs] if limit_logs else idx
    n_done = sum((ds_out / "_state" / f"{safe(l)}.json").exists() for l, _ in idx)
    log(f"[{ds}] {len(idx)} logs, {n_done} already done -> output {ds_out}")
    for i, (log_id, thunk) in enumerate(todo, 1):
        if (ds_out / "_state" / f"{safe(log_id)}.json").exists():
            continue
        log(f"[{ds}] log {i}/{len(idx)} {log_id}")
        process_log(ds, log_id, thunk, ds_out, stride, keep_cache)
        write_manifest(ds_out, ds, len(idx))
    s = write_manifest(ds_out, ds, len(idx))
    log(f"[{ds}] {s['logs_done']}/{s['logs_total']} logs, {s['scenes']} scenes" + ("  (complete)" if s["complete"] else ""))


# ------------------------------------------------------------------ AV2: validate only
AV2_REQUIRED = {"track_id", "object_type", "object_category", "timestep", "position_x", "position_y", "heading",
                "velocity_x", "velocity_y", "scenario_id", "focal_track_id", "city"}


def run_av2(limit):
    import pyarrow.parquet as pq
    ds_out = OUT / "av2"
    (ds_out / "_state").mkdir(parents=True, exist_ok=True)
    done_f = ds_out / "_state" / "validated.csv"
    done = set(pd.read_csv(done_f).scene_id) if done_f.exists() else set()
    dirs = sorted(p for p in (ROOT / "AV2 Motion").iterdir() if p.is_dir())
    dirs = dirs[:limit] if limit else dirs
    log(f"[av2] {len(dirs)} scenes, {len(done)} already validated (no copy: ScenarioMiner reads 'AV2 Motion/' as is)")
    new = not done_f.exists()
    with open(done_f, "a", encoding="utf-8") as f:
        if new:
            f.write("scene_id,ok,reason\n")
        for i, d in enumerate(dirs, 1):
            if d.name in done:
                continue
            pqf, js = d / f"scenario_{d.name}.parquet", d / f"log_map_archive_{d.name}.json"
            if not (pqf.exists() and js.exists()):
                ok, why = False, "missing_file"
            else:
                miss = AV2_REQUIRED - set(pq.read_schema(pqf).names)
                ok, why = (not miss), (f"missing_cols {sorted(miss)}" if miss else "")
            f.write(f"{d.name},{ok},{why}\n")
            if i % 1000 == 0:
                f.flush()
                log(f"[av2] {i}/{len(dirs)}")
    v = pd.read_csv(done_f)
    LM.save_json(dict(dataset="av2", scenes=int(len(v)), ok=int(v.ok.sum()), path=str(ROOT / "AV2 Motion"),
                      note="already ScenarioMiner input; no .xodr generated (ScenarioMiner uses its straight_road.xodr)"),
                 ds_out / "summary.json")
    log(f"[av2] {int(v.ok.sum())}/{len(v)} scenes valid")


def status():
    from .loaders import log_index
    print(f"{'dataset':<12}{'logs':>12}{'scenes':>9}  state")
    for ds in DATASETS:
        d = OUT / ds
        n_total = len(log_index(ds, ROOT))
        n_done = len(list((d / "_state").glob("*.json"))) if d.exists() else 0
        n_sc = sum(1 for p in d.iterdir() if p.is_dir() and not p.name.startswith(("_", "."))) if d.exists() else 0
        part = [p.stem for p in (d / "_cache").glob("*.parquet")] if d.exists() else []
        st = "complete" if n_done == n_total else ("in progress: " + ", ".join(part) if part else "not started" if not n_done else "partial")
        print(f"{ds:<12}{n_done:>5}/{n_total:<6}{n_sc:>9}  {st}")
    f = OUT / "av2" / "_state" / "validated.csv"
    print(f"{'av2':<12}{'validated':>12}{(len(pd.read_csv(f)) if f.exists() else 0):>9}  (no copy)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", nargs="+", default=[], help=f"{' '.join(DATASETS)} av2 | all")
    ap.add_argument("--stride", type=int, default=80, help="window step in frames (110 = no overlap)")
    ap.add_argument("--limit-logs", type=int, default=None, help="only the first N logs (test)")
    ap.add_argument("--keep-cache", action="store_true", help="keep _cache/<log>.parquet (QA output) after a log")
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args()
    if a.status or not a.dataset:
        status()
        return
    dss = DATASETS + ["av2"] if "all" in a.dataset else a.dataset
    try:
        for ds in dss:
            if ds == "av2":
                run_av2(a.limit_logs)
            elif ds in DATASETS:
                run_dataset(ds, a.stride, a.limit_logs, a.keep_cache)
            else:
                sys.exit(f"unknown dataset {ds}")
    except KeyboardInterrupt:
        log("interrupted - run the same command again to resume")
        sys.exit(130)


if __name__ == "__main__":
    main()
