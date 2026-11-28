"""Lane maps in Argoverse-2 `log_map_archive` form (+ OpenDRIVE) for the ScenarioMiner export (`sm_prep.py`).

ScenarioMiner's detector (P-055 `pipeline_core/detect.py`) reads, per scene, `lane_segments` (left/right boundary,
centerline, left/right_neighbor_id, successors/predecessors) and `pedestrian_crossings` (edge1/edge2). Cut-in needs
lane polygons *and* the neighbour relation; pedestrian crossing uses crosswalk polygons or "on a lane, walking across".

Internal lane = dict(left, right, center: (n,2) arrays ordered along the driving direction, kind 'VEHICLE'|'BIKE').

Sources
  - lanes_lanelet2(osm)      SinD: Lanelet2 lanelets (metres stored as lat/lon around 0,0), crosswalk subtype -> crossing
  - lanes_xodr(xodr)         VRUD / UIT digitised site: lane boundaries rebuilt from esmini `odrplot` lane centres
  - infer_lanes(points)      datasets without a lane map (AMIT, CityArtery, VNTraffic, UIT clips without a site map):
                             traffic corridors traced through the moving-vehicle point cloud, split into virtual lanes
Every source then goes through the same steps: orient_by_traffic (lane direction = majority of the traffic in it),
topology (neighbours from shared boundaries, successors from end/start points, intersection flag from crossing lanes),
to_av2_json. Per scene the map is cropped (crop_map) and written as JSON + a plain OpenDRIVE (map_to_xodr).
"""
import json
import os
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from matplotlib.path import Path as MplPath
from scipy.signal import savgol_filter
from scipy.spatial import cKDTree

from .common import wrap
from .maps import K as LL2_K, write_xodr

ROOT = Path(__file__).resolve().parents[1]
ODRPLOT = os.getenv("ODRPLOT") or str(ROOT / "tools" / "esmini_pkg" / "esmini-demo" / "bin" / "odrplot.exe")


# ------------------------------------------------------------------ geometry helpers
def _arclen(p):
    return np.r_[0.0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]


def resample(p, n):
    p = np.asarray(p, float)
    s = _arclen(p)
    if s[-1] < 1e-6:
        return np.repeat(p[:1], n, axis=0)
    t = np.linspace(0, s[-1], n)
    return np.c_[np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])]


def _tangent(c):
    d = np.gradient(c, axis=0)
    return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)


def _left_normal(t):
    return np.c_[-t[:, 1], t[:, 0]]


def dist_to_polyline(p, c, chunk=4000):
    """distance of points p (n,2) to polyline c (m,2) and heading of the nearest segment"""
    a, b = c[:-1], c[1:]
    ab = b - a
    l2 = np.maximum((ab ** 2).sum(1), 1e-9)
    ang = np.arctan2(ab[:, 1], ab[:, 0])
    D, A = np.empty(len(p)), np.empty(len(p))
    for i in range(0, len(p), chunk):
        q = p[i:i + chunk]
        t = np.clip(((q[:, None, :] - a[None]) * ab[None]).sum(2) / l2[None], 0, 1)
        d = np.linalg.norm(q[:, None, :] - (a[None] + t[..., None] * ab[None]), axis=2)
        j = d.argmin(1)
        D[i:i + chunk], A[i:i + chunk] = d[np.arange(len(q)), j], ang[j]
    return D, A


def make_lane(b1, b2, kind="VEHICLE", step=1.0):
    """Two boundary polylines -> lane; centre ordered like b1, 'left' = boundary on the left of that direction."""
    b1, b2 = np.asarray(b1, float), np.asarray(b2, float)
    if len(b1) < 2 or len(b2) < 2:
        return None
    L = max(_arclen(b1)[-1], _arclen(b2)[-1])
    if L < 1.0:
        return None
    n = int(np.clip(np.ceil(L / step) + 1, 2, 600))
    A, B = resample(b1, n), resample(b2, n)
    if np.hypot(*(A[0] - B[-1])) + np.hypot(*(A[-1] - B[0])) < np.hypot(*(A[0] - B[0])) + np.hypot(*(A[-1] - B[-1])):
        B = B[::-1]
    c = (A + B) / 2
    t = _tangent(c)
    side = np.mean(t[:, 0] * (A - c)[:, 1] - t[:, 1] * (A - c)[:, 0])
    left, right = (A, B) if side > 0 else (B, A)
    if np.median(np.hypot(*(left - right).T)) < 0.5:
        return None
    return dict(left=left, right=right, center=c, kind=kind)


def reverse_lane(ln):
    return dict(ln, left=ln["right"][::-1].copy(), right=ln["left"][::-1].copy(), center=ln["center"][::-1].copy())


def lane_width(ln):
    return float(np.median(np.hypot(*(ln["left"] - ln["right"]).T)))


def _poly(ln):
    return MplPath(np.vstack([ln["left"], ln["right"][::-1]]))


def _bbox(arrs, pad=0.0):
    a = np.vstack(arrs)
    return a[:, 0].min() - pad, a[:, 1].min() - pad, a[:, 0].max() + pad, a[:, 1].max() + pad


def _bb_overlap(a, b):
    return a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]


# ------------------------------------------------------------------ sources
def lanes_lanelet2(osm_path):
    """SinD Lanelet2: x = lon*K, y = lat*K. Returns (lanes, crossings); crossings = [(edge1, edge2)]."""
    r = ET.parse(osm_path).getroot()
    nodes = {n.get("id"): (float(n.get("lon")) * LL2_K, float(n.get("lat")) * LL2_K) for n in r.iter("node")}
    ways = {w.get("id"): np.array([nodes[nd.get("ref")] for nd in w.iter("nd") if nd.get("ref") in nodes])
            for w in r.iter("way")}
    lanes, cross = [], []
    for rel in r.iter("relation"):
        tags = {t.get("k"): t.get("v") for t in rel.iter("tag")}
        if tags.get("type") != "lanelet":
            continue
        m = {x.get("role"): x.get("ref") for x in rel.iter("member")}
        if not ({"left", "right"} <= m.keys() and m["left"] in ways and m["right"] in ways):
            continue
        ln = make_lane(ways[m["left"]], ways[m["right"]])
        if ln is None:
            continue
        if tags.get("subtype") == "crosswalk":
            cross.append((ln["left"], ln["right"]))
        else:
            lanes.append(dict(ln, kind="BIKE" if tags.get("subtype") == "bicycle_lane" else "VEHICLE"))
    return lanes, cross


def lanes_xodr(xodr_path):
    """OpenDRIVE -> driving lanes, via esmini `odrplot` (lane centre polylines per road / lane section, 1 m step,
    lane 0 = reference line). Boundaries rebuilt outwards: outer_k = 2*centre_k - inner_k. Right lanes (id < 0) run
    along s, left lanes against s (right-hand traffic); orient_by_traffic() corrects any exception."""
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([ODRPLOT, str(Path(xodr_path).resolve())], cwd=tmp, capture_output=True, timeout=300)
        f = Path(tmp) / "track.csv"
        if not f.exists():
            raise RuntimeError(f"odrplot produced no track.csv for {xodr_path} (ODRPLOT={ODRPLOT})")
        groups, cur = {}, None
        for line in open(f):
            p = [x.strip() for x in line.split(",")]
            if p[0] == "lane":
                cur = []
                groups.setdefault((p[1], p[2]), {})[int(p[3])] = (p[4], cur)
            elif cur is not None and len(p) >= 2:
                cur.append((float(p[0]), float(p[1])))
    lanes = []
    for g in groups.values():
        if 0 not in g or len(g[0][1]) < 2:
            continue
        ref = np.array(g[0][1])
        for sgn in (1, -1):
            inner, k = ref, sgn
            while k in g:
                typ, pts = g[k]
                c = np.array(pts)
                if len(c) < 2:
                    break
                if len(c) != len(inner):
                    c = resample(c, len(inner))
                outer = 2 * c - inner
                if typ == "driving":
                    ln = make_lane(inner, outer)
                    if ln is not None:
                        lanes.append(reverse_lane(ln) if sgn > 0 else ln)
                inner, k = outer, k + sgn
    return lanes


def infer_lanes(P, H, T, lane_w=3.3, step=2.0, lon_half=2.0, lat_max=12.0, ang_tol=30.0, min_tracks=3, gap=1.5,
                max_turn=12.0, min_len=12.0, veh_w=1.8, max_corridors=300, seed=0):
    """Lane map from trajectories (no map in the dataset).

    P (n,2) positions, H (n,) motion headings, T (n,) track ids of MOVING motor vehicles.
    1. Trace corridors: from the densest not-yet-covered point, step `step` m along the local traffic direction; at each
       step take the points within +-lon_half along / +-lat_max across with heading within ang_tol, keep the laterally
       contiguous block around the trace (gaps > `gap` m separate parallel roads), re-centre on the block's 5-95 %
       spread, turn towards the block's mean heading (<= max_turn deg per step). Stop when < min_tracks distinct tracks
       support the step, or when the trace runs into an existing corridor with the same heading (merge).
    2. Corridor width = 5-95 % lateral spread + one vehicle width; split into round(width / lane_w) virtual lanes of
       equal width (these are NOT painted lanes: in mixed / motorbike traffic they only discretise the road).
    """
    rng = np.random.default_rng(seed)
    ang_tol, max_turn = np.radians(ang_tol), np.radians(max_turn)
    tree = cKDTree(P)
    covered = np.zeros(len(P), bool)
    R = float(np.hypot(lat_max, lon_half))
    corridors = []                    # list of dict(c (k,2), h (k,), lo (k,), hi (k,))
    ctree = [None]                    # kd-tree over all accepted corridor samples
    csamp = []                        # (x, y, h, lo, hi) per accepted sample

    def window(c, h):
        idx = np.asarray(tree.query_ball_point(c, R), int)
        if len(idx) == 0:
            return None
        u, n = np.array([np.cos(h), np.sin(h)]), np.array([-np.sin(h), np.cos(h)])
        d = P[idx] - c
        lon, lat = d @ u, d @ n
        m = (np.abs(lon) <= lon_half) & (np.abs(wrap(H[idx] - h)) <= ang_tol) & (np.abs(lat) <= lat_max)
        if m.sum() < min_tracks:
            return None
        idx, lat = idx[m], lat[m]
        o = np.argsort(lat)
        ls = lat[o]
        cuts = np.r_[0, np.nonzero(np.diff(ls) > gap)[0] + 1, len(ls)]
        best, bd = None, np.inf
        for a, b in zip(cuts[:-1], cuts[1:]):
            dist = 0.0 if ls[a] <= 0 <= ls[b - 1] else min(abs(ls[a]), abs(ls[b - 1]))
            if dist < bd:
                best, bd = (a, b), dist
        if bd > gap:
            return None
        sel, lb = idx[o][best[0]:best[1]], ls[best[0]:best[1]]
        if len(np.unique(T[sel])) < min_tracks:
            return None
        lo, hi = np.percentile(lb, [5, 95])
        hm = np.arctan2(np.sin(H[sel]).mean(), np.cos(H[sel]).mean())
        return sel, float(lo), float(hi), float(hm)

    def in_existing(c, h):
        if ctree[0] is None:
            return False
        for j in ctree[0].query_ball_point(c, lat_max + 1.0):
            x, y, hh, lo, hi = csamp[j]
            if abs(wrap(hh - h)) > np.radians(25):
                continue
            dx, dy = c[0] - x, c[1] - y
            lon, lat = dx * np.cos(hh) + dy * np.sin(hh), -dx * np.sin(hh) + dy * np.cos(hh)
            if abs(lon) <= step and lo - 0.5 <= lat <= hi + 0.5:
                return True
        return False

    def trace(c, h, back):
        out = []
        for _ in range(600):
            mv = h + (np.pi if back else 0.0)
            c2 = c + step * np.array([np.cos(mv), np.sin(mv)])
            w = window(c2, h)
            if w is None:
                break
            _, lo, hi, hm = w
            h = wrap(h + np.clip(wrap(hm - h), -max_turn, max_turn))
            shift = float(np.clip((lo + hi) / 2, -1.0, 1.0))
            c2 = c2 + shift * np.array([-np.sin(h), np.cos(h)])
            out.append((c2[0], c2[1], h, lo - shift, hi - shift))
            if in_existing(c2, h):
                break
            if len(out) > 20:
                prev = np.array([(o[0], o[1]) for o in out[:-10]])
                if np.min(np.hypot(*(prev - c2).T)) < step * 0.75:
                    break                       # closed a loop (roundabout)
            c = c2
        return out

    support = np.array([len(x) for x in tree.query_ball_point(P, 3.0)]) if len(P) <= 60000 else None
    order = rng.permutation(len(P))[:20000] if support is None else np.argsort(-support)
    if support is None:
        sub = order
        s_sup = np.array([len(x) for x in tree.query_ball_point(P[sub], 3.0)])
        order = sub[np.argsort(-s_sup)]
    for i in order:
        if len(corridors) >= max_corridors:
            break
        if covered[i] or in_existing(P[i], H[i]):
            covered[i] = True
            continue
        w0 = window(P[i], H[i])
        if w0 is None:
            covered[i] = True
            continue
        sel0, lo, hi, hm = w0
        c0 = P[i] + (lo + hi) / 2 * np.array([-np.sin(hm), np.cos(hm)])
        mid = [(c0[0], c0[1], hm, lo - (lo + hi) / 2, hi - (lo + hi) / 2)]
        samp = trace(c0, hm, True)[::-1] + mid + trace(c0, hm, False)
        arr = np.array(samp)
        c = arr[:, :2]
        if _arclen(c)[-1] < min_len:
            covered[sel0] = True
            covered[i] = True
            continue
        # mark covered points
        for x, y, hh, lo_, hi_ in samp:
            idx = np.asarray(tree.query_ball_point((x, y), R), int)
            if len(idx) == 0:
                continue
            d = P[idx] - (x, y)
            lon, lat = d @ (np.cos(hh), np.sin(hh)), d @ (-np.sin(hh), np.cos(hh))
            m = (np.abs(lon) <= step) & (lat >= lo_ - 0.5) & (lat <= hi_ + 0.5) & (np.abs(wrap(H[idx] - hh)) <= ang_tol)
            covered[idx[m]] = True
        covered[i] = True
        corridors.append(dict(c=c, h=arr[:, 2], lo=arr[:, 3], hi=arr[:, 4]))
        csamp.extend(samp)
        ctree[0] = cKDTree(np.array([(s[0], s[1]) for s in csamp]))

    lanes = []
    for cor in corridors:
        c = cor["c"]
        if len(c) >= 7:
            c = np.c_[savgol_filter(c[:, 0], 7, 2), savgol_filter(c[:, 1], 7, 2)]
        lo = np.convolve(np.pad(cor["lo"], 2, mode="edge"), np.ones(5) / 5, "valid")
        hi = np.convolve(np.pad(cor["hi"], 2, mode="edge"), np.ones(5) / 5, "valid")
        left_off, right_off = hi + veh_w / 2, lo - veh_w / 2          # lateral offsets (left positive)
        W = left_off - right_off
        nl = int(np.clip(round(float(np.median(W)) / lane_w), 1, 6))
        nrm = _left_normal(_tangent(c))
        for k in range(nl):                                          # k = 0 is the leftmost virtual lane
            a = left_off - W * k / nl
            b = left_off - W * (k + 1) / nl
            ln = make_lane(c + nrm * a[:, None], c + nrm * b[:, None])
            if ln is not None:
                lanes.append(dict(ln, kind="VEHICLE", virtual=True))
    return lanes, len(corridors)


# ------------------------------------------------------------------ shared steps
def traffic_points(clean, every=2, max_pts=300000, seed=0):
    """moving motor-vehicle points of a QA-cleaned log: positions, motion heading, track id"""
    from .common import MOTOR
    d = clean[clean.type.isin(MOTOR) & clean.ok & ~clean.parked & (clean.v > 2.0)]
    d = d[(d.f % every) == 0]
    if len(d) > max_pts:
        d = d.sample(max_pts, random_state=seed)
    return d[["x", "y"]].to_numpy(float), np.arctan2(d.vy.to_numpy(float), d.vx.to_numpy(float)), \
        d.aid.astype(str).to_numpy()


def _inside_mask(lanes, P):
    inside = np.zeros(len(P), bool)
    for ln in lanes:
        if ln["kind"] != "VEHICLE":
            continue
        bb = _bbox([ln["left"], ln["right"]])
        m = (P[:, 0] >= bb[0]) & (P[:, 0] <= bb[2]) & (P[:, 1] >= bb[1]) & (P[:, 1] <= bb[3]) & ~inside
        if m.any():
            idx = np.nonzero(m)[0]
            inside[idx[_poly(ln).contains_points(P[idx])]] = True
    return inside


def coverage(lanes, P):
    """share of moving-vehicle points that lie on some VEHICLE lane"""
    return float(_inside_mask(lanes, P).mean()) if len(P) else float("nan")


def orient_by_traffic(lanes, P, H, min_pts=10, frac=0.65):
    """reverse lanes whose traffic mostly drives against the centreline direction; returns number reversed"""
    nrev = 0
    for i, ln in enumerate(lanes):
        if ln["kind"] != "VEHICLE":
            continue
        bb = _bbox([ln["left"], ln["right"]])
        m = (P[:, 0] >= bb[0]) & (P[:, 0] <= bb[2]) & (P[:, 1] >= bb[1]) & (P[:, 1] <= bb[3])
        if m.sum() < min_pts:
            continue
        idx = np.nonzero(m)[0]
        idx = idx[_poly(ln).contains_points(P[idx])]
        if len(idx) < min_pts:
            continue
        if len(idx) > 3000:
            idx = idx[:: len(idx) // 3000 + 1]
        _, ang = dist_to_polyline(P[idx], ln["center"])
        if np.mean(np.cos(H[idx] - ang) < 0) > frac:
            lanes[i] = reverse_lane(ln)
            nrev += 1
    return nrev


def topology(lanes, tol=0.8, min_shared=8.0, cos_par=np.cos(np.radians(25))):
    """neighbours (A.left ~ B.right with the same direction over >= min_shared m or 40 % of A), successors
    (A end ~ B start, or A ends inside B heading the same way), intersection flag (crossed by another lane)."""
    n = len(lanes)
    bbs = [_bbox([ln["left"], ln["right"]], pad=1.0) for ln in lanes]
    for ln in lanes:
        ln.update(left_nb=None, right_nb=None, succ=[], pred=[], inter=False, w=lane_width(ln),
                  length=float(_arclen(ln["center"])[-1]))
    veh = [i for i in range(n) if lanes[i]["kind"] == "VEHICLE"]
    for i in veh:
        A = lanes[i]
        tA = _tangent(A["center"])
        hA = np.arctan2(tA[:, 1], tA[:, 0])
        sp = A["length"] / max(len(A["center"]) - 1, 1)
        best = {"left": (0.0, None), "right": (0.0, None)}
        cross = np.zeros(len(A["center"]), bool)
        for j in veh:
            if j == i or not _bb_overlap(bbs[i], bbs[j]):
                continue
            B = lanes[j]
            for side, mine, theirs in (("left", "left", "right"), ("right", "right", "left")):
                d, ang = dist_to_polyline(A[mine], B[theirs])
                ok = (d < tol) & (np.cos(ang - hA) > cos_par)
                shared = ok.sum() * sp
                if shared >= min(min_shared, 0.4 * A["length"]) and shared > best[side][0]:
                    best[side] = (shared, j)
            d, ang = dist_to_polyline(A["center"], B["center"])
            cross |= (d < B["w"] / 2) & (np.abs(np.cos(ang - hA)) < np.cos(np.radians(40)))
            # successor
            e, hend = A["center"][-1], hA[-1]
            s0 = B["center"][1] - B["center"][0]
            if np.hypot(*(e - B["center"][0])) < max(1.0, 0.35 * B["w"]) and \
                    np.cos(np.arctan2(s0[1], s0[0]) - hend) > np.cos(np.radians(45)):
                A["succ"].append(j)
            elif np.hypot(*(e - B["center"][-1])) > 2.0 and _poly(B).contains_point(e):
                dd, aa = dist_to_polyline(e[None], B["center"])
                if np.cos(aa[0] - hend) > np.cos(np.radians(30)):
                    A["succ"].append(j)                          # merges into the middle of B
        A["left_nb"], A["right_nb"] = best["left"][1], best["right"][1]
        A["inter"] = bool(cross.mean() > 0.3)
    for i in veh:
        for j in lanes[i]["succ"]:
            if i not in lanes[j]["pred"]:
                lanes[j]["pred"].append(i)
    return lanes


def simplify(p, tol=0.05):
    """Douglas-Peucker: drop vertices closer than tol (m) to the simplified line (keeps curves, thins straights)"""
    p = np.asarray(p, float)
    if len(p) <= 2:
        return p
    keep = np.zeros(len(p), bool)
    keep[[0, -1]] = True
    stack = [(0, len(p) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        ab = p[b] - p[a]
        L = np.hypot(*ab)
        q = p[a + 1:b] - p[a]
        d = np.abs(ab[0] * q[:, 1] - ab[1] * q[:, 0]) / L if L > 1e-9 else np.hypot(*q.T)
        k = int(np.argmax(d))
        if d[k] > tol:
            keep[a + 1 + k] = True
            stack += [(a, a + 1 + k), (a + 1 + k, b)]
    return p[keep]


def _pts(a, nd=2):
    return [{"x": round(float(x), nd), "y": round(float(y), nd), "z": 0.0} for x, y in simplify(a)]


def to_av2_json(lanes, crossings, id0=1):
    """AV2 `log_map_archive` dict. Lane ids = id0 + index (ints, like AV2)."""
    ls = {}
    for i, ln in enumerate(lanes):
        lid = id0 + i

        def nid(j):
            return None if j is None else id0 + j
        mark = "NONE" if ln.get("virtual") else "UNKNOWN"
        ls[str(lid)] = dict(
            id=lid, is_intersection=bool(ln.get("inter", False)), lane_type=ln["kind"],
            left_lane_boundary=_pts(ln["left"]), right_lane_boundary=_pts(ln["right"]), centerline=_pts(ln["center"]),
            left_lane_mark_type=mark, right_lane_mark_type=mark,
            left_neighbor_id=nid(ln.get("left_nb")), right_neighbor_id=nid(ln.get("right_nb")),
            predecessors=[nid(j) for j in ln.get("pred", [])], successors=[nid(j) for j in ln.get("succ", [])])
    pc = {}
    for k, (e1, e2) in enumerate(crossings):
        cid = id0 + len(lanes) + k
        pc[str(cid)] = dict(id=cid, edge1=_pts(e1), edge2=_pts(e2))
    return dict(drivable_areas={}, lane_segments=ls, pedestrian_crossings=pc)


def _xy(lst):
    return np.array([[p["x"], p["y"]] for p in lst], float)


def crop_map(m, bbox):
    """keep lanes / crossings with any point inside bbox (xmin, ymin, xmax, ymax); dangling references dropped"""
    def hit(arrs):
        a = np.vstack([_xy(x) for x in arrs])
        return bool(((a[:, 0] >= bbox[0]) & (a[:, 0] <= bbox[2]) & (a[:, 1] >= bbox[1]) & (a[:, 1] <= bbox[3])).any())
    ls = {k: v for k, v in m["lane_segments"].items()
          if hit([v["centerline"], v["left_lane_boundary"], v["right_lane_boundary"]])}
    keep = {int(k) for k in ls}
    out = {}
    for k, v in ls.items():
        v = dict(v)
        for nb in ("left_neighbor_id", "right_neighbor_id"):
            if v[nb] is not None and v[nb] not in keep:
                v[nb] = None
        v["successors"] = [s for s in v["successors"] if s in keep]
        v["predecessors"] = [s for s in v["predecessors"] if s in keep]
        out[k] = v
    pc = {k: v for k, v in m["pedestrian_crossings"].items() if hit([v["edge1"], v["edge2"]])}
    return dict(drivable_areas={}, lane_segments=out, pedestrian_crossings=pc)


def map_to_xodr(m, path, name="scene"):
    """AV2-style map -> OpenDRIVE (one road per lane / crosswalk, world coordinates, no junction topology)"""
    items = []
    for v in m["lane_segments"].values():
        L, R = _xy(v["left_lane_boundary"]), _xy(v["right_lane_boundary"])
        n = max(len(L), len(R), 2)
        L, R = resample(L, n), resample(R, n)
        items.append(dict(center=simplify((L + R) / 2), width=max(float(np.median(np.hypot(*(L - R).T))), 0.5),
                          kind="driving" if v["lane_type"] == "VEHICLE" else "biking"))
    for v in m["pedestrian_crossings"].values():
        e1, e2 = _xy(v["edge1"]), _xy(v["edge2"])
        n = max(len(e1), len(e2), 2)
        e1, e2 = resample(e1, n), resample(e2, n)
        if np.hypot(*(e1[0] - e2[-1])) < np.hypot(*(e1[0] - e2[0])):
            e2 = e2[::-1]
        items.append(dict(center=simplify((e1 + e2) / 2), width=max(float(np.median(np.hypot(*(e1 - e2).T))), 0.5), kind="sidewalk"))
    return write_xodr(items, path, origin=(0.0, 0.0), name=name)


def save_json(obj, path):
    path = Path(path)
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, separators=(",", ":"))
    os.replace(tmp, path)
