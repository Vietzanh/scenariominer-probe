"""Lane map from a nadir (top-down drone) image of the empty road: painted markings -> lane lines -> lanes.

Used by sm_prep for AMIT (background image shipped with the data, GSD in the metadata) and UIT (background =
median of the clip's frames stabilised onto its reference frame). Pixel <-> world: x = u*s, y = -v*s for both
(the trajectories of both datasets are in that frame, see loaders._amit_one and uit.prep_clip).

Pipeline (all thresholds in metres, converted with the image scale s):
  1. road mask      where moving vehicles drove (trajectory points -> pixels), dilated: drops roofs / parking lots
  2. paint mask     white top-hat (paint brighter than the asphalt, threshold median + 10 MAD) | yellow (hue +
                    saturation top-hat: yellow paint is hardly brighter than asphalt), inside the road mask
  3. components     thin + elongated (width <= 0.35 m, length >= 1 m)       -> line pieces (dashes, solid lines)
                    0.3-1.0 m wide, 1.5-8 m long, rectangular               -> crosswalk bars
                    anything else (arrows, text, stop lines, cars)          -> ignored
  4. lines          pieces chained when the next one starts <= 15 m ahead on the same line (lateral <= 0.35 m,
                    baseline-relative); a line needs >= 3 m of paint and must run with the traffic near it
                    (median angle to vehicle headings within 4 m <= 25 deg: drops overhead wires, pole shadows)
  5. lanes          between two neighbouring lines 2.3-5.8 m apart (no line in between); a line with traffic but
                    no line beyond it (kerb without paint) gets a lane up to the traffic's 95 % lateral extent (max 4 m; dropped where it
                    mostly overlaps a lane between painted lines)
  6. crosswalks     bars clustered (DBSCAN 2 m, >= 3 bars) -> rectangle; edges along the walking direction
Lane direction is not visible in the image: lanemap.orient_by_traffic() sets it. Areas without paint (junction box,
roundabout ring) are left to lanemap.infer_lanes() on the traffic not covered by image lanes (fusion in sm_prep).
"""
import io
import json
import re
import zipfile
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .lanemap import make_lane, resample, _arclen

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ backgrounds + pixel <-> world
def amit_gsd(log_id):
    """GSD (m/px) of an AMIT video from <site>_metadata.docx ('Ground Sample Distance (GSD)' row, one per video)"""
    site = log_id.split("-")[0]
    x = zipfile.ZipFile(ROOT / "AMIT" / site / f"{site}_metadata.docx").read("word/document.xml").decode("utf8")
    paras = [re.sub("<[^>]+>", "", p) for p in re.findall(r"<w:p[ >].*?</w:p>", x, flags=re.S)]
    paras = [p.strip() for p in paras if p.strip()]
    vids = [p for p in paras if re.fullmatch(rf"{site}-\d+", p)]
    k = next(i for i, p in enumerate(paras) if p.startswith("Ground Sample Distance"))
    vals = [float(p) for p in paras[k + 1:k + 1 + len(vids)]]
    return dict(zip(vids, vals))[log_id]


def amit_background(log_id):
    img = cv2.imread(str(ROOT / "AMIT" / log_id.split("-")[0] / f"{log_id}_background.jpg"))
    return img, amit_gsd(log_id)


def uit_background(log_id, n_frames=40):
    """median of n_frames frames of the clip warped onto its reference frame (vehicles masked out with their boxes)"""
    from . import uit
    prep = json.load(open(uit.PREP / f"{log_id}_prep.json"))
    video, (f0, f1) = prep["video"], prep["frames"]
    ix, b = uit.zip_index(), uit.boxes_table()
    b = b[b.video == video].copy()
    b["frame"] = b.frame + uit.BOX_FRAME_OFFSET
    b = b[(b.frame >= max(f0, 0)) & (b.frame <= f1)]
    frames = sorted(b.frame.unique())
    pick = [frames[0]] + list(np.asarray(frames)[np.linspace(1, len(frames) - 1, n_frames - 1).astype(int)])
    Hs, _ = uit.stabilise(ix, video, pick, b[b.frame.isin(pick)])
    pre = f"test/frames/{video}/"
    sub = ix[ix.name.str.startswith(pre)].copy()
    sub["frame"] = sub.name.str.slice(len(pre), len(pre) + 6).astype(int)
    where = dict(zip(sub.frame, zip(sub.zip, sub.name)))
    zips, stack = {}, []
    for f in pick:
        zn, nm = where[f]
        zf = zips.setdefault(zn, zipfile.ZipFile(uit.UIT / zn))
        im = cv2.imdecode(np.frombuffer(zf.read(nm), np.uint8), cv2.IMREAD_COLOR).astype(np.float32)
        for x, y, w, h in b[b.frame == f][["x", "y", "w", "h"]].values:
            im[int(max(y - 3, 0)):int(y + h + 3), int(max(x - 3, 0)):int(x + w + 3)] = np.nan
        H, W = im.shape[:2]
        stack.append(cv2.warpPerspective(im, Hs[f], (W, H), flags=cv2.INTER_LINEAR, borderValue=np.nan))
    st = np.stack(stack)
    bg = np.empty(st.shape[1:], np.float32)
    import warnings
    with warnings.catch_warnings():                            # all-NaN pixels (outside every warped frame) -> 0
        warnings.simplefilter("ignore", RuntimeWarning)
        for r in range(0, st.shape[1], 120):                   # row blocks: bounded memory for nanmedian
            bg[r:r + 120] = np.nanmedian(st[:, r:r + 120], axis=0)
    bg = np.nan_to_num(bg, nan=0).clip(0, 255).astype(np.uint8)
    return bg, prep["scale_m_per_px"]


# ------------------------------------------------------------------ extraction
def _road_mask(shape, P_pix, s):
    H, W = shape
    m = np.zeros((H, W), np.float32)
    u = np.clip(P_pix[:, 0].astype(int), 0, W - 1)
    v = np.clip(P_pix[:, 1].astype(int), 0, H - 1)
    np.add.at(m, (v, u), 1.0)
    m = cv2.GaussianBlur(m, (0, 0), max(1.0, 0.5 / s)) > 0.01
    k = int(round(1.5 / s)) | 1
    return cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0


def _components(img, road, s):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    k = int(round(1.6 / s)) | 1
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(np.float32)
    vals = th[road]
    # robust: most of the road is bare asphalt -> median + 10 MAD (mean + k*std is pulled up by the paint itself)
    med = float(np.median(vals)) if vals.size else 0.0
    thr = max(30.0, med + 10 * float(np.median(np.abs(vals - med)))) if vals.size else 40.0
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # yellow paint is barely brighter than asphalt in grey levels -> contrast in SATURATION instead
    sat_th = cv2.morphologyEx(hsv[..., 1], cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    yellow = (hsv[..., 0] >= 10) & (hsv[..., 0] <= 38) & (hsv[..., 1] >= 70) & (hsv[..., 2] >= 80) & (sat_th > 40)
    paint = (((th > thr) | yellow) & road).astype(np.uint8)
    # white and yellow paint labelled separately: a yellow centre line touching white marks / shadow edges would
    # otherwise become one big blob and be rejected
    white_m = ((th > thr) & ~yellow & road).astype(np.uint8)
    yellow_m = (yellow & road).astype(np.uint8)
    n1, lab1, st1, _ = cv2.connectedComponentsWithStats(white_m, 8)
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats(yellow_m, 8)
    lab = np.where(lab2 > 0, lab2 + n1 - 1, lab1)
    st = np.vstack([st1, st2[1:]])
    n = n1 + n2 - 1
    pieces, bars = [], []
    for c in range(1, n):
        area = st[c, cv2.CC_STAT_AREA]
        if area * s * s < 0.05:
            continue
        x0, y0, w, h = st[c, 0], st[c, 1], st[c, 2], st[c, 3]
        ys, xs = np.nonzero(lab[y0:y0 + h, x0:x0 + w] == c)
        pts = np.c_[xs + x0, ys + y0].astype(np.float32)
        (cx, cy), (a, b), ang = cv2.minAreaRect(pts)
        L, Wd = max(a, b) * s, min(a, b) * s
        if a < b:
            ang += 90.0
        t = np.radians(ang)
        d = np.array([np.cos(t), np.sin(t)])
        rect = area / max(a * b, 1.0)
        thick = area * s / max(max(a, b), 1.0)                     # mean thickness (m): robust to a slight bend
        if thick <= 0.3 and L >= 1.0 and (Wd <= 0.35 or L >= 6.0):
            ylw = bool(yellow[ys + y0, xs + x0].mean() > 0.3)
            if L < 6.0:
                half = max(a, b) / 2
                pieces.append(dict(p=np.array([cx, cy]) - d * half, q=np.array([cx, cy]) + d * half, L=L, yellow=ylw))
            else:                                                   # long (possibly curved) line: centroids every 3 m
                tt = (pts - (cx, cy)) @ d
                nb = int(np.ceil(L / 3.0))
                edges = np.linspace(tt.min(), tt.max() + 1e-6, nb + 1)
                cen = [pts[(tt >= e0) & (tt < e1)].mean(0) for e0, e1 in zip(edges[:-1], edges[1:])
                       if ((tt >= e0) & (tt < e1)).sum() >= 3]
                for p_, q_ in zip(cen[:-1], cen[1:]):
                    pieces.append(dict(p=p_, q=q_, L=float(np.linalg.norm(q_ - p_) * s), yellow=ylw))
        elif 0.3 <= Wd <= 1.0 and 1.5 <= L <= 8.0 and rect >= 0.6:
            bars.append(dict(c=np.array([cx, cy]), d=d, L=L, W=Wd))
    return pieces, bars, paint


def _chain(pieces, s, max_gap=15.0, lat0=0.4, lat_per_m=0.03, max_ang=15.0, base=10.0):
    """link collinear pieces into lines; returns list of (n,2) pixel polylines with paint length.
    The direction used to look ahead is the chain's own baseline over its last `base` m (a single 2-3 m dash has a
    direction error of a few degrees); both ends of a candidate piece must lie on that line within
    lat0 + lat_per_m * distance."""
    if not pieces:
        return []
    cos_max = np.cos(np.radians(max_ang))
    used = np.zeros(len(pieces), bool)
    order = np.argsort([-pc["L"] for pc in pieces])
    lines = []

    def tol(lon):
        return (lat0 + lat_per_m * max(lon, 0.0) * s) / s

    def extend(pts, forward):
        while True:
            P = np.array(pts if forward else pts[::-1])
            b = P[-1]
            back = np.nonzero(np.hypot(*(P - b).T) >= base / s)[0]
            a = P[back[-1]] if len(back) else P[0]
            d = (b - a) / max(np.linalg.norm(b - a), 1e-9)
            best, bj, bflip = None, None, False
            for j in np.nonzero(~used)[0]:
                for flip in (False, True):
                    p, q = (pieces[j]["q"], pieces[j]["p"]) if flip else (pieces[j]["p"], pieces[j]["q"])
                    e = (q - p) / max(np.linalg.norm(q - p), 1e-9)
                    if e @ d < cos_max:
                        continue
                    rp, rq = p - b, q - b
                    lon, lat = rp @ d, abs(d[0] * rp[1] - d[1] * rp[0])
                    lonq, latq = rq @ d, abs(d[0] * rq[1] - d[1] * rq[0])
                    if -0.5 / s <= lon <= max_gap / s and lat <= tol(lon) and latq <= tol(lonq):
                        score = lon * s + 10 * lat * s
                        if best is None or score < best:
                            best, bj, bflip = score, j, flip
            if bj is None:
                return pts
            used[bj] = True
            p, q = (pieces[bj]["q"], pieces[bj]["p"]) if bflip else (pieces[bj]["p"], pieces[bj]["q"])
            pts = pts + [p, q] if forward else [q, p] + pts

    for i in order:
        if used[i]:
            continue
        used[i] = True
        pts = extend(extend([pieces[i]["p"], pieces[i]["q"]], True), False)
        P = np.array(pts)
        paint = sum(np.linalg.norm(P[k + 1] - P[k]) for k in range(0, len(P) - 1, 2)) * s
        if paint >= 3.0:
            lines.append((P, paint))
    return lines


def _crosswalks(bars, s):
    if len(bars) < 3:
        return []
    from sklearn.cluster import DBSCAN
    C = np.array([b["c"] for b in bars])
    lab = DBSCAN(eps=2.0 / s, min_samples=3).fit_predict(C)
    out = []
    for k in set(lab) - {-1}:
        idx = np.nonzero(lab == k)[0]
        B = [bars[i] for i in idx]
        dirs = np.array([b["d"] if b["d"] @ B[0]["d"] >= 0 else -b["d"] for b in B])
        along_bar = dirs.mean(0)
        along_bar /= np.linalg.norm(along_bar)
        walk = np.array([-along_bar[1], along_bar[0]])                 # pedestrians walk across the bars
        pc = C[idx]
        m = pc.mean(0)
        t = (pc - m) @ walk
        half_w = np.median([b["W"] for b in B]) / 2 / s
        half_l = np.median([b["L"] for b in B]) / 2 / s
        a, b_ = m + walk * (t.min() - half_w), m + walk * (t.max() + half_w)
        out.append((np.array([a - along_bar * half_l, b_ - along_bar * half_l]),
                    np.array([a + along_bar * half_l, b_ + along_bar * half_l])))
    return out


def extract(img, s, to_pix, to_world, P, H):
    """img BGR (vehicles removed), s m/px; P (n,2) world points of moving vehicles, H their headings.
       -> lanes (lanemap format, world), crossings [(edge1, edge2)] world, debug dict"""
    Ppix = np.c_[to_pix(P[:, 0], P[:, 1])]
    road = _road_mask(img.shape[:2], Ppix, s)
    pieces, bars, paint = _components(img, road, s)
    lines_pix = _chain(pieces, s)
    lines, n_cross_flow = [], 0
    ptree = cKDTree(P) if len(P) else None
    for Lp, paint_m in lines_pix:
        W = np.c_[to_world(Lp[:, 0], Lp[:, 1])]
        n = int(max(2, np.ceil(_arclen(W)[-1] / 1.0) + 1))
        W = resample(W, n)
        # a lane line runs WITH the traffic next to it; overhead wires / shadows of poles cut across it
        if ptree is not None:
            t = np.gradient(W, axis=0)
            ang = np.arctan2(t[:, 1], t[:, 0])
            diffs = []
            for k, q in enumerate(ptree.query_ball_point(W, 4.0)):
                if q:
                    dd = np.abs(np.angle(np.exp(1j * (H[q] - ang[k]))))
                    diffs.append(np.minimum(dd, np.pi - dd))
            diffs = np.concatenate(diffs) if diffs else np.array([])
            if len(diffs) >= 20 and np.median(diffs) > np.radians(25):
                n_cross_flow += 1
                continue
        lines.append(W)
    lanes = _lanes_between(lines, P)
    # a kerb-side lane (traffic extent, no paint) is dropped where it mostly overlaps a lane between two painted lines
    from matplotlib.path import Path as MplPath
    painted = [MplPath(np.vstack([l["left"], l["right"][::-1]])) for l in lanes if l["source"] == "image"]
    lanes = [l for l in lanes if l["source"] == "image"
             or not painted or np.mean(np.any([pp.contains_points(l["center"]) for pp in painted], axis=0)) < 0.5]
    cross = [tuple(np.c_[to_world(e[:, 0], e[:, 1])] for e in cw) for cw in _crosswalks(bars, s)]
    dbg = dict(n_pieces=len(pieces), n_bars=len(bars), n_lines=len(lines), n_lines_across_traffic=n_cross_flow,
               lines=lines, road=road, paint=paint)
    return lanes, cross, dbg


def _lanes_between(lines, P, w_min=2.3, w_max=5.8, kerb_max=4.0, min_run=6):
    """lanes between neighbouring lines (+ kerb-side lanes from the traffic extent)"""
    if not lines:
        return []
    allp = np.vstack(lines)
    owner = np.concatenate([np.full(len(l), k) for k, l in enumerate(lines)])
    tree = cKDTree(allp)
    ptree = cKDTree(P) if len(P) else None
    lanes = []
    for k, C in enumerate(lines):
        t = np.gradient(C, axis=0)
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
        nrm = np.c_[-t[:, 1], t[:, 0]]                                  # left of the line's point order
        for side in (1, -1):
            other = np.full((len(C), 2), np.nan)
            src = np.full(len(C), -1)
            for i, (c, nv) in enumerate(zip(C, nrm * side)):
                idx = tree.query_ball_point(c, w_max + 0.5)
                best = None
                for j in idx:
                    if owner[j] == k:
                        continue
                    r = allp[j] - c
                    lat, lon = r @ nv, abs(r @ t[i])
                    if lat > 0.5 and lon < 1.0 and (best is None or lat < best[0]):
                        best = (lat, j)
                if best is not None and w_min <= best[0] <= w_max:
                    other[i], src[i] = allp[best[1]], owner[best[1]]
            # runs with the same neighbour line -> one lane (each pair once: only from the lower line index)
            i = 0
            while i < len(C):
                j = src[i]
                if j < 0 or j < k:
                    i += 1
                    continue
                e = i
                while e + 1 < len(C) and src[e + 1] == j:
                    e += 1
                if e - i + 1 >= min_run:
                    ln = make_lane(C[i:e + 1], other[i:e + 1])
                    if ln is not None:
                        lanes.append(dict(ln, kind="VEHICLE", source="image"))
                i = e + 1
        # kerb side: no painted neighbour on that side but traffic there -> lane up to the traffic extent
        if ptree is None:
            continue
        for side in (1, -1):
            nv_all = nrm * side
            ext = np.full(len(C), np.nan)
            for i, (c, nv) in enumerate(zip(C, nv_all)):
                idx = tree.query_ball_point(c, w_max + 0.5)
                if any(owner[j] != k and 0.5 < (allp[j] - c) @ nv < w_max and abs((allp[j] - c) @ t[i]) < 1.0
                       for j in idx):
                    continue                                            # a painted neighbour exists
                q = ptree.query_ball_point(c, kerb_max + 1.0)
                if len(q) < 20:
                    continue
                r = P[q] - c
                lat, lon = r @ nv, np.abs(r @ t[i])
                lat = lat[(lon < 2.0) & (lat > 0)]
                if len(lat) >= 20 and np.percentile(lat, 95) >= 2.0:
                    ext[i] = min(np.percentile(lat, 95) + 0.9, kerb_max)
            ok = np.isfinite(ext)
            i = 0
            while i < len(C):
                if not ok[i]:
                    i += 1
                    continue
                e = i
                while e + 1 < len(C) and ok[e + 1]:
                    e += 1
                if e - i + 1 >= min_run:
                    w = np.median(ext[i:e + 1])
                    ln = make_lane(C[i:e + 1], C[i:e + 1] + nv_all[i:e + 1] * w)
                    if ln is not None:
                        lanes.append(dict(ln, kind="VEHICLE", source="image_kerb"))
                i = e + 1
    return lanes


def overlay(img, lanes, cross, dbg, to_pix, path):
    """debug image: paint (green), lines (yellow), lanes (blue, kerb lanes orange), crosswalks (magenta)"""
    out = img.copy()
    out[dbg["paint"] > 0] = (0, 255, 0)
    for ln in lanes:
        poly = np.vstack([ln["left"], ln["right"][::-1]])
        pu = np.c_[to_pix(poly[:, 0], poly[:, 1])].astype(np.int32)
        col = (0, 140, 255) if ln.get("source") == "image_kerb" else (255, 80, 0)
        ov = out.copy()
        cv2.fillPoly(ov, [pu], col)
        out = cv2.addWeighted(ov, 0.25, out, 0.75, 0)
        cv2.polylines(out, [pu], True, col, 2)
    for L in dbg["lines"]:
        cv2.polylines(out, [np.c_[to_pix(L[:, 0], L[:, 1])].astype(np.int32)], False, (0, 255, 255), 2)
    for e1, e2 in cross:
        poly = np.vstack([e1, e2[::-1]])
        cv2.polylines(out, [np.c_[to_pix(poly[:, 0], poly[:, 1])].astype(np.int32)], True, (255, 0, 255), 3)
    cv2.imwrite(str(path), out)
