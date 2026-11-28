"""UIT-ADrone (test split) -> metric trajectories for the pipeline.

The dataset is NOT a trajectory dataset: it is an anomaly-detection / object-detection benchmark.
  - test/frames/<video>/<%06d>.jpg : every 5th frame of a 30 fps 1920x1080 nadir drone video (=> 6 Hz), split over
    65 Google-Drive zip parts (each part is an independent zip, frames of one video are spread over ~11-42 parts)
  - test.json : COCO detection boxes (bbox x,y,w,h in px + category), NO track id, NO world coordinates
  - test/test_frame_mask/<video>.npy : per-extracted-frame 0/1 anomaly label (video-level semantics, not per object)
  - snippets-*.zip : mp4 clips (30 fps) of the videos (only one part of the snippet set is present)

This module builds trajectories for a SMALL CLIP of a video (frames are read straight from the zips, nothing is
extracted to disk):
  1. boxes of the clip from test.json (duplicate image entries / duplicate boxes removed)
  2. camera-motion compensation: ORB features on the ground (boxes masked) matched to the clip's first frame,
     RANSAC homography per frame (fallback: chain through the previous frame)
  3. multi-object tracking in the stabilised image: Hungarian assignment on distance to a constant-velocity
     prediction, size-dependent gate, class-mismatch penalty, track dropped after 3 missed steps (0.5 s)
  4. metric scale (m/px) from cars (clips with < 3 moving cars borrow it, see fallback_scale): an axis-aligned box of a car with image heading t has
     w = L|cos t| + W|sin t|, h = L|sin t| + W|cos t|; least squares per moving car track -> L_px,
     scale = UIT_CAR_LEN / median(L_px)   (ASSUMPTION: no altitude/FOV calibration is published; the video name
     gives the altitude for some videos ('50m_90d' = 50 m, camera pointing straight down) -> used as a sanity check)
  5. 6 Hz -> 10 Hz (PCHIP inside segments, never across gaps > 0.6 s); x right, y up (image y flipped)

Run:  python -m scenario_probe.uit [--clip VIDEO:F0:F1 ...]   -> processed/uit_prep/<video>_<f0>_<f1>.parquet
Then: python -m scenario_probe.run --dataset uit
"""
import argparse, io, json, time, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
UIT = ROOT / "UIT"
PREP = ROOT / "processed" / "uit_prep"
FPS, STEP = 30, 5                       # source video fps, extracted-frame stride (=> 6 Hz)
# Boxes listed for image k match image k-5 (checked: 85-90 % of moving boxes in 2 clips, constant over time and class,
# see Dataset_Analysis / CLAUDE.md) -> off-by-one extracted frame in test.json; shift box frames by -STEP.
BOX_FRAME_OFFSET = -STEP
UIT_CAR_LEN = 4.5                      # ASSUMPTION: median car length (m) in the scene, sets the metric scale
UIT_TYPES = {"bus": "bus", "car": "car", "van": "car", "truck": "truck", "motorbike": "motorcycle",
             "bike": "bicycle", "ped": "pedestrian", "tricycle": "tricycle"}
DEFAULT_CLIPS = ["DJI_0141:0:2700", "50m_90d_morning_ngatuanninh_16_3:0:2700"]   # 90 s each, two different sites


# ---------------------------------------------------------------- indexes (cached)
def boxes_table():
    p = PREP / "boxes.parquet"
    if p.exists():
        return pd.read_parquet(p)
    d = json.load(open(UIT / "test.json"))
    cats = {c["id"]: c["name"] for c in d["categories"]}
    img = {im["id"]: im["file_name"] for im in d["images"]}
    rows = [(img[a["image_id"]], a["image_id"], cats[a["category_id"]], *a["bbox"])
            for a in d["annotations"] if a["image_id"] in img]      # 33 boxes point to a non-existent image id
    b = pd.DataFrame(rows, columns=["file", "image_id", "cat", "x", "y", "w", "h"])
    b["video"] = b.file.str.split("/").str[0]
    b["frame"] = b.file.str.split("/").str[1].str.slice(0, 6).astype(int)
    # some frames are listed twice as different images: keep the image with more boxes
    n = b.groupby(["video", "frame", "image_id"]).size().rename("n").reset_index()
    keep = n.sort_values("n").drop_duplicates(["video", "frame"], keep="last").image_id
    b = b[b.image_id.isin(set(keep))].drop_duplicates(["video", "frame", "cat", "x", "y", "w", "h"])
    PREP.mkdir(parents=True, exist_ok=True)
    b.drop(columns="file").to_parquet(p)
    return b.drop(columns="file")


def zip_index():
    p = PREP / "zip_index.parquet"
    if p.exists():
        return pd.read_parquet(p)
    rows = []
    for z in sorted(UIT.glob("test-*.zip")):
        for i in zipfile.ZipFile(z).infolist():
            if not i.is_dir() and i.filename.startswith("test/"):
                rows.append((z.name, i.filename))
    ix = pd.DataFrame(rows, columns=["zip", "name"])
    PREP.mkdir(parents=True, exist_ok=True)
    ix.to_parquet(p)
    return ix


def anomaly_mask(ix, video):
    r = ix[ix.name == f"test/test_frame_mask/{video}.npy"]
    if not len(r):
        return None
    return np.load(io.BytesIO(zipfile.ZipFile(UIT / r.zip.iloc[0]).read(r.name.iloc[0])))


# ---------------------------------------------------------------- camera motion
def stabilise(ix, video, frames, boxes, ds=0.5):
    """homography of each frame (full-res px) to the first frame of the clip"""
    import cv2
    pre = f"test/frames/{video}/"
    sub = ix[ix.name.str.startswith(pre)].copy()
    sub["frame"] = sub.name.str.slice(len(pre), len(pre) + 6).astype(int)
    where = dict(zip(sub.frame, zip(sub.zip, sub.name)))
    zips = {}
    orb = cv2.ORB_create(4000, fastThreshold=10)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    S = np.diag([ds, ds, 1.0])
    Si = np.linalg.inv(S)
    bb = {f: g[["x", "y", "w", "h"]].values for f, g in boxes.groupby("frame")}

    def feats(f):
        zn, nm = where[f]
        zf = zips.setdefault(zn, zipfile.ZipFile(UIT / zn))
        im = cv2.imdecode(np.frombuffer(zf.read(nm), np.uint8), cv2.IMREAD_GRAYSCALE)
        im = cv2.resize(im, None, fx=ds, fy=ds, interpolation=cv2.INTER_AREA)
        m = np.full(im.shape, 255, np.uint8)
        for x, y, w, h in bb.get(f, []):                          # moving objects must not drive the homography
            cv2.rectangle(m, (int((x - 4) * ds), int((y - 4) * ds)), (int((x + w + 4) * ds), int((y + h + 4) * ds)), 0, -1)
        return orb.detectAndCompute(im, m)

    def match(a, b):
        ka, da = a; kb, db = b
        if da is None or db is None:
            return None, 0
        good = [m for m, n in (p for p in bf.knnMatch(da, db, k=2) if len(p) == 2) if m.distance < 0.75 * n.distance]
        if len(good) < 30:
            return None, len(good)
        pa = np.float32([ka[m.queryIdx].pt for m in good]); pb = np.float32([kb[m.trainIdx].pt for m in good])
        H, inl = cv2.findHomography(pa, pb, cv2.RANSAC, 2.0)
        return H, int(inl.sum()) if inl is not None else 0

    ref = feats(frames[0])
    Hs, info, prev, Hprev = {frames[0]: np.eye(3)}, [], ref, np.eye(3)
    for f in frames[1:]:
        cur = feats(f)
        H, n = match(cur, ref)
        how = "ref"
        if H is None or n < 80:
            H1, n1 = match(cur, prev)
            if H1 is not None:
                H, n, how = Hprev @ H1, n1, "chain"
        if H is None:
            H, how = Hprev, "hold"
        Hs[f] = Si @ H @ S
        info.append((f, n, how))
        prev, Hprev = cur, H
    return Hs, pd.DataFrame(info, columns=["frame", "inliers", "how"])


def warp_pts(H, x, y):
    p = H @ np.vstack([x, y, np.ones_like(x)])
    return p[0] / p[2], p[1] / p[2]


# ---------------------------------------------------------------- tracking
def track(det, max_miss=3):
    """det: frame, u, v (stabilised centre px), w, h, cat. Returns det with column tid."""
    from scipy.optimize import linear_sum_assignment
    det = det.sort_values("frame").reset_index(drop=True)
    tid = np.full(len(det), -1)
    tracks, nxt = {}, 0          # id -> dict(u, v, du, dv, last, miss, size, cat)
    for f, g in det.groupby("frame", sort=True):
        ids = [k for k, t in tracks.items() if t["miss"] <= max_miss]
        gi = g.index.values
        if ids and len(gi):
            T = [tracks[k] for k in ids]
            k_steps = np.array([(f - t["last"]) / STEP for t in T])
            pu = np.array([t["u"] + t["du"] * s for t, s in zip(T, k_steps)])
            pv = np.array([t["v"] + t["dv"] * s for t, s in zip(T, k_steps)])
            size = np.array([t["size"] for t in T])
            have_v = np.array([t["n"] >= 2 for t in T])
            gate = np.where(have_v, np.maximum(20, 0.6 * size), np.maximum(35, 1.2 * size)) * np.sqrt(k_steps)
            d = np.hypot(pu[:, None] - g.u.values[None], pv[:, None] - g.v.values[None])
            c = d / gate[:, None]
            c += 0.5 * (np.array([t["cat"] for t in T])[:, None] != g.cat.values[None])
            c[d > gate[:, None]] = 1e6
            r, k = linear_sum_assignment(c)
            used = set()
            for a, b in zip(r, k):
                if c[a, b] >= 1e6:
                    continue
                t, row = T[a], g.loc[gi[b]]
                s = (f - t["last"]) / STEP
                du, dv = (row.u - t["u"]) / s, (row.v - t["v"]) / s
                al = 0.6 if t["n"] >= 2 else 1.0
                t.update(du=al * du + (1 - al) * t["du"], dv=al * dv + (1 - al) * t["dv"], u=row.u, v=row.v, last=f,
                         miss=0, n=t["n"] + 1, size=0.7 * t["size"] + 0.3 * max(row.w, row.h))
                tid[gi[b]] = ids[a]
                used.add(b)
            new = [b for b in range(len(gi)) if b not in used]
        else:
            new = list(range(len(gi)))
        for k in tracks:
            if tracks[k]["last"] != f:
                tracks[k]["miss"] += 1
        for b in new:
            row = g.loc[gi[b]]
            tracks[nxt] = dict(u=row.u, v=row.v, du=0.0, dv=0.0, last=f, miss=0, n=1, size=max(row.w, row.h), cat=row["cat"])
            tid[gi[b]] = nxt
            nxt += 1
    det["tid"] = tid
    # class: majority vote per track
    det["cat"] = det.groupby("tid").cat.transform(lambda s: s.mode().iloc[0])
    return det


# ---------------------------------------------------------------- metric scale & sizes
def box_dims(g, min_step_px=4.0):
    """least-squares (L, W) in px of a moving track from axis-aligned boxes + motion heading"""
    if len(g) < 5:
        return np.nan, np.nan, 0
    u = g.u.rolling(3, center=True, min_periods=1).mean().values
    v = g.v.rolling(3, center=True, min_periods=1).mean().values
    du, dv = np.gradient(u), np.gradient(v)
    mv = np.hypot(du, dv) > min_step_px
    if mv.sum() < 4:
        return np.nan, np.nan, int(mv.sum())
    t = np.arctan2(dv, du)[mv]
    c, s = np.abs(np.cos(t)), np.abs(np.sin(t))
    A = np.vstack([np.column_stack([c, s]), np.column_stack([s, c])])
    y = np.concatenate([g.w.values[mv], g.h.values[mv]])
    if np.linalg.cond(A) > 50:                        # heading ~45 deg everywhere: L and W not separable
        return np.nan, np.nan, int(mv.sum())
    L, W = np.linalg.lstsq(A, y, rcond=None)[0]
    if W > L:
        L, W = W, L
    return L, W, int(mv.sum())


def _video_group(video):
    """'DJI' for DJI_xxxx videos, '<alt>m' for videos named with their flight altitude (50m_90d_..., 70m_90d_...)"""
    if video.startswith("DJI"):
        return "DJI"
    head = video.split("m_")[0]
    return f"{head}m" if head.isdigit() else video


def fallback_scale(video):
    """m/px for a clip with < 3 moving cars, borrowed from MEASURED clips only (scale_source == 'clip'):
      1. video     : median scale of the other clips of the same video (same flight -> same altitude; spread between
                     clips of one video: median 4 %, max 13 %)
      2. group     : median of the per-video medians of the group (DJI_*: 32 videos, spread 6 %; 50m_*: 13.5 %)
      3. altitude  : altitude in the video name x median (scale / altitude) of the measured named-altitude videos
                     (ASSUMPTION: same camera / field of view)
    -> (scale, source, reference text). Raises SystemExit if nothing applies."""
    rows = []
    for p in PREP.glob("*_prep.json"):
        r = json.load(open(p))
        if r.get("scale_source", "clip") == "clip" and r.get("scale_m_per_px"):
            rows.append((r["video"], r["scale_m_per_px"]))
    m = pd.DataFrame(rows, columns=["video", "scale"])
    same = m[m.video == video]
    if len(same):
        return float(same.scale.median()), "video", f"median of {len(same)} measured clip(s) of {video}"
    per_video = m.groupby("video").scale.median()
    grp = _video_group(video)
    g = per_video[[(_video_group(v) == grp) for v in per_video.index]]
    if len(g):
        return float(g.median()), "group", f"median of {len(g)} measured {grp} video(s)"
    alt_of = {v: float(v.split("m_")[0]) for v in per_video.index if v.split("m_")[0].isdigit()}
    if video.split("m_")[0].isdigit() and alt_of:
        k = float(np.median([per_video[v] / a for v, a in alt_of.items()]))
        alt = float(video.split("m_")[0])
        return k * alt, "altitude", f"{alt:.0f} m x median scale/altitude of {len(alt_of)} measured video(s)"
    raise SystemExit(f"{video}: too few moving cars and no reference scale")


def prep_clip(video, f0, f1, ix=None, boxes=None):
    t0 = time.time()
    ix = zip_index() if ix is None else ix
    b = (boxes_table() if boxes is None else boxes)
    b = b[b.video == video].copy()
    b["frame"] = b.frame + BOX_FRAME_OFFSET
    b = b[(b.frame >= max(f0, 0)) & (b.frame <= f1)]
    frames = sorted(b.frame.unique())
    if not frames:
        raise SystemExit(f"no annotated frames for {video} in [{f0},{f1}]")
    Hs, hinfo = stabilise(ix, video, frames, b)
    # camera motion = displacement of the image centre w.r.t. the reference frame
    cu, cv_ = zip(*[warp_pts(Hs[f], np.array([960.0]), np.array([540.0])) for f in frames])
    cam = np.hypot(np.ravel(cu) - 960, np.ravel(cv_) - 540)
    det = b.assign(cx=b.x + b.w / 2, cy=b.y + b.h / 2)
    u, v = np.empty(len(det)), np.empty(len(det))
    for f, idx in det.groupby("frame").groups.items():
        uu, vv = warp_pts(Hs[f], det.loc[idx, "cx"].values, det.loc[idx, "cy"].values)
        u[det.index.get_indexer(idx)], v[det.index.get_indexer(idx)] = uu, vv
    det["u"], det["v"] = u, v
    det = track(det[["frame", "u", "v", "w", "h", "cat", "x", "y"]])
    # metric scale from cars
    dims = {tid: box_dims(g) for tid, g in det.groupby("tid")}
    cat = det.groupby("tid").cat.first()
    car_L = np.array([dims[k][0] for k in dims if cat[k] == "car" and np.isfinite(dims[k][0])])
    car_W = np.array([dims[k][1] for k in dims if cat[k] == "car" and np.isfinite(dims[k][1])])
    if len(car_L) >= 3:
        L_px = float(np.median(car_L))
        s, scale_source, scale_ref = UIT_CAR_LEN / L_px, "clip", f"{len(car_L)} moving cars"
    else:                                   # too few cars: borrow the scale (same video > same group > altitude)
        L_px = float(np.median(car_L)) if len(car_L) else float("nan")
        s, scale_source, scale_ref = fallback_scale(video)
    # tracks -> metric, 10 Hz
    from scipy.interpolate import PchipInterpolator
    log = f"{video}_{f0}_{f1}"
    out = []
    for tid, g in det.groupby("tid"):
        g = g.sort_values("frame")
        if len(g) < 2:
            continue
        t = g.frame.values / FPS
        X, Y = g.u.values * s, -g.v.values * s
        L, W, _ = dims[tid]
        typ = UIT_TYPES.get(cat[tid], "unknown")
        cuts = np.nonzero(np.diff(t) > 0.6)[0] + 1
        for seg in np.split(np.arange(len(t)), cuts):
            if len(seg) < 2:
                continue
            ts = t[seg]
            grid = np.arange(np.ceil(ts[0] * 10 - 1e-9), np.floor(ts[-1] * 10 + 1e-9) + 1).astype(int)
            if len(grid) < 2:
                continue
            tg = grid / 10
            out.append(pd.DataFrame({
                "log_id": log, "track_id": str(tid), "type": typ, "raw_type": cat[tid], "f": grid,
                "x": PchipInterpolator(ts, X[seg])(tg), "y": PchipInterpolator(ts, Y[seg])(tg),
                "yaw": np.nan, "v_raw": np.nan,
                "length": L * s if typ not in ("pedestrian",) and np.isfinite(L) else np.nan,
                "width": W * s if typ not in ("pedestrian",) and np.isfinite(W) else np.nan, "is_ego": False}))
    tr = pd.concat(out, ignore_index=True)
    PREP.mkdir(parents=True, exist_ok=True)
    tr.to_parquet(PREP / f"{log}.parquet")
    det.to_parquet(PREP / f"{log}_pixel_tracks.parquet")
    mask = anomaly_mask(ix, video)
    tl = det.groupby("tid").frame.agg(lambda f: (f.max() - f.min()) / FPS)
    alt = None
    if video.split("m_")[0].isdigit():
        alt = float(video.split("m_")[0])
    rep = dict(
        log=log, video=video, frames=[int(f0), int(f1)], n_images=len(frames), duration_s=round((frames[-1] - frames[0]) / FPS, 1),
        n_boxes=int(len(det)), boxes_per_image=round(len(det) / len(frames), 1),
        classes=det.drop_duplicates("tid").cat.value_counts().to_dict(),
        camera_motion_px=dict(median=round(float(np.median(cam)), 1), max=round(float(cam.max()), 1)),
        homography=dict(median_inliers=int(hinfo.inliers.median()), min_inliers=int(hinfo.inliers.min()),
                        how=hinfo.how.value_counts().to_dict()),
        n_tracks=int(det.tid.nunique()), track_len_s=dict(median=round(float(tl.median()), 1),
                                                         p90=round(float(tl.quantile(0.9)), 1),
                                                         share_ge_3s=round(float((tl >= 3).mean()), 2)),
        scale_m_per_px=round(s, 4), scale_source=scale_source, scale_ref=scale_ref,
        car_len_px_median=round(L_px, 1) if np.isfinite(L_px) else None, n_cars_for_scale=int(len(car_L)),
        car_width_m_median=round(float(np.median(car_W)) * s, 2) if len(car_W) else None,
        implied_hfov_deg=(round(float(np.degrees(2 * np.arctan(1920 * s / 2 / alt))), 1) if alt else None),
        altitude_from_name_m=alt,
        anomaly_share=(round(float(mask[f0 // STEP: f1 // STEP + 1].mean()), 2) if mask is not None else None),
        runtime_s=round(time.time() - t0, 1))
    json.dump(rep, open(PREP / f"{log}_prep.json", "w"), indent=1)
    hinfo.to_csv(PREP / f"{log}_homography.csv", index=False)
    return rep


CLIP_MAX_S, CLIP_MIN_S, RUN_GAP_FRAMES = 90.0, 11.0, 30


def all_clips(b):
    """every annotated stretch of every test video -> clips of <= CLIP_MAX_S (same length regime as the validated
    90 s clips: stabilisation is relative to the clip's first frame, the m/px scale is estimated per clip).
    A stretch = annotated frames with gaps <= 1 s; split into 90 s clips from its start; stretches < CLIP_MIN_S (shorter than one
    11 s ScenarioMiner scene) are skipped."""
    out = []
    b = b.assign(frame=b.frame + BOX_FRAME_OFFSET)
    for v, g in b.groupby("video"):
        f = np.sort(g.frame.unique())
        f = f[f >= 0]
        cuts = np.nonzero(np.diff(f) > RUN_GAP_FRAMES)[0]
        for a, z in zip(np.r_[0, cuts + 1], np.r_[cuts, len(f) - 1]):
            f0, f1 = int(f[a]), int(f[z])
            dur = (f1 - f0) / FPS
            if dur < CLIP_MIN_S:
                continue
            # fixed 90 s clips from the stretch start (so the earlier clips VIDEO_0_2700 are reproduced exactly);
            # a tail shorter than CLIP_MIN_S is merged into the previous clip
            L = int(CLIP_MAX_S * FPS)
            starts = list(range(f0, f1, L))
            if len(starts) > 1 and (f1 - starts[-1]) / FPS < CLIP_MIN_S:
                starts.pop()
            for k, a_ in enumerate(starts):
                z_ = starts[k + 1] if k + 1 < len(starts) else f1
                out.append((v, a_, z_ - z_ % STEP))
    return out


def run_all(ix, b, retry_failed=False):
    """--all: resumable over all clips; a failing clip (e.g. < 3 moving cars for the scale) is logged and skipped"""
    clips = all_clips(b)
    log_p = PREP / "all_clips.csv"
    prev = pd.read_csv(log_p) if log_p.exists() else pd.DataFrame(columns=["clip", "status"])
    last = prev.drop_duplicates("clip", keep="last")                        # a retried clip has 2 rows
    done = set(last[last.status == "ok"]["clip"] if retry_failed else last["clip"])   # ["clip"]: .clip is a method
    print(f"{len(clips)} clips, {len(done)} already attempted", flush=True)
    for i, (v, f0, f1) in enumerate(clips, 1):
        name = f"{v}_{f0}_{f1}"
        if name in done or (PREP / f"{name}.parquet").exists():
            continue
        t0 = time.time()
        try:
            r = prep_clip(v, f0, f1, ix, b)
            status, note = "ok", (f"tracks={r.get('n_tracks')} scale={r.get('scale_m_per_px')} "
                                  f"scale_source={r.get('scale_source')}")
        except (SystemExit, Exception) as e:                    # prep_clip raises SystemExit on unusable clips
            status, note = "failed", str(e)[:200]
        row = pd.DataFrame([dict(clip=name, video=v, f0=f0, f1=f1, status=status, note=note,
                                 seconds=round(time.time() - t0, 1))])
        row.to_csv(log_p, mode="a", header=not log_p.exists(), index=False)
        print(f"[{i}/{len(clips)}] {name}: {status} {note} ({time.time() - t0:.0f} s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", nargs="*", default=DEFAULT_CLIPS, help="VIDEO:F0:F1 (source frame numbers, 30 fps)")
    ap.add_argument("--all", action="store_true", help="every annotated stretch of every test video, as clips of "
                    "<= 90 s (resumable; log in processed/uit_prep/all_clips.csv)")
    ap.add_argument("--retry-failed", action="store_true", help="with --all: re-run clips logged as failed "
                    "(e.g. after adding the fallback scale)")
    a = ap.parse_args()
    ix, b = zip_index(), boxes_table()
    if a.all:
        return run_all(ix, b, a.retry_failed)
    for c in a.clip:
        v, f0, f1 = c.rsplit(":", 2)
        print(json.dumps(prep_clip(v, int(f0), int(f1), ix, b), indent=1, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
