"""Actor-level quality assurance.

Principle: a faulty actor (or a faulty part of an actor's track) is fixed, split, or removed; the scene is never
removed because of it.  Ego and non-ego actors are treated identically.

Per-track pipeline
  1. drop rows with NaN position, drop duplicate (track, frame) rows
  2. fill short gaps (<= MAX_FILL frames) by interpolation, split the track at longer gaps
  3. split the track at position jumps (step > v_max*dt*1.5 + 0.5 m  -> ID switch / teleport)
  4. drop segments shorter than MIN_FRAMES
  5. Savitzky-Golay smoothing of x,y -> v, a_lon, velocity heading (consistent derivatives for every dataset);
     window adapted to the track's position noise (1.1 s for clean drone tracks, 2.1-3.1 s for jittery on-board
     perception tracks)
  6. kinematic plausibility: speed above the type limit in > BAD_FRAC of frames -> drop (a 'pedestrian' moving at
     cyclist speed is relabelled bicycle instead); |acc| / yaw-rate spikes only mark frames unusable (ok=False)
     because they come from derivative noise, not from a wrong actor. Never-moving vehicles get parked=True.
  7. heading: missing or inconsistent with motion direction -> replaced by motion heading (fix, not drop)
  8. footprint: missing or outside the type's plausible range -> type default (fix, not drop)
  9. scene-level ghost check: two tracks of the same kind co-located (or a pedestrian riding on a 2/3-wheeler)
     for most of the shorter one's life -> drop the shorter one
Output columns added: aid (actor id after splitting), v, a_lon, vx, vy, yaw (cleaned), ok (frame usable by detectors),
edge (first/last EDGE frames of the segment).
"""
import collections
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from scipy.spatial import cKDTree
from .common import (DT, DEFAULT_DIMS, DIM_RANGE, V_MAX, A_MAX, A_MAX_DEFAULT, YAW_RATE_MAX, NON_AGENT, PED, wrap)

MIN_FRAMES = 10      # 1.0 s
MAX_FILL = 3         # frames
EDGE = 10            # frames at each end of a segment flagged as 'edge'
BAD_FRAC = 0.20
SG_WIN, SG_POLY = 11, 2
NOISE_LO, NOISE_HI = 0.03, 0.15   # m, residual of positions w.r.t. a 1.1 s Savitzky-Golay fit
GHOST_R = {"veh": 1.0, "two": 0.3, "ped": 0.2, "rider": 0.6}
GHOST_MIN_FRAMES, GHOST_FRAC = 10, 0.5


def _sg(arr, win, deriv=0):
    return savgol_filter(arr, win, SG_POLY, deriv=deriv, delta=DT, mode="interp")


def _segments(g):
    """split one track (sorted by f) at long gaps and jumps; returns list of (DataFrame, reasons)"""
    f = g.f.values
    gap = np.diff(f)
    typ = g.type.iloc[0]
    step = np.hypot(np.diff(g.x.values), np.diff(g.y.values)) / np.maximum(gap, 1)
    jump = step > V_MAX.get(typ, 45) * DT * 1.5 + 0.5
    cut = (gap > MAX_FILL + 1) | jump
    idx = np.split(np.arange(len(g)), np.nonzero(cut)[0] + 1)
    notes = []
    if (gap > MAX_FILL + 1).any():
        notes.append("split_gap")
    if jump.any():
        notes.append(f"split_jump x{int(jump.sum())}")
    return [g.iloc[i] for i in idx], notes


def _fill(seg):
    """interpolate missing frames (gaps <= MAX_FILL) inside a segment"""
    f0, f1 = seg.f.iloc[0], seg.f.iloc[-1]
    if f1 - f0 + 1 == len(seg):
        return seg, 0
    full = seg.set_index("f").reindex(np.arange(f0, f1 + 1))
    n_new = int(full.x.isna().sum())
    yaw_u = np.unwrap(full.yaw.dropna().values) if full.yaw.notna().any() else None
    if yaw_u is not None:
        full.loc[full.yaw.notna(), "yaw"] = yaw_u
    num = ["x", "y", "yaw", "v_raw", "length", "width"]
    full[num] = full[num].interpolate(limit_area="inside")
    full = full.ffill()
    full.index.name = "f"
    full = full.reset_index()
    full["yaw"] = wrap(full.yaw)
    return full, n_new


def clean_log(df):
    """df: canonical long table of ONE log. Returns (clean_df, report_rows)."""
    report, segs_out = [], []
    df = df.dropna(subset=["x", "y"])
    for tid, g in df.groupby("track_id", sort=False):
        n_raw = len(g)
        notes = []
        g = g.sort_values("f")
        dup = g.duplicated("f")
        if dup.any():
            notes.append(f"dup_rows x{int(dup.sum())}")
            g = g[~dup]
        typ = g.type.iloc[0]
        base = dict(log_id=g.log_id.iloc[0], track_id=tid, type=typ, is_ego=bool(g.is_ego.iloc[0]), n_raw=n_raw)
        if typ in NON_AGENT:
            report.append(dict(base, aid=tid, n_out=n_raw, status="kept_non_agent", reasons="", fixes=""))
            gg = g.assign(aid=tid, v=g.v_raw.fillna(0), a_lon=0.0, vx=0.0, vy=0.0, ok=False, edge=False,
                          parked=True, pos_noise=np.nan)
            gg["length"], gg["width"] = DEFAULT_DIMS[typ]
            segs_out.append(gg)
            continue
        parts, split_notes = _segments(g)
        notes += split_notes
        for k, seg in enumerate(parts):
            aid = tid if len(parts) == 1 else f"{tid}#{k}"
            fixes, reasons = list(notes), []
            seg, n_fill = _fill(seg)
            if n_fill:
                fixes.append(f"filled x{n_fill}")
            n = len(seg)
            if n < MIN_FRAMES:
                report.append(dict(base, aid=aid, n_out=0, status="dropped", reasons="too_short", fixes=";".join(fixes)))
                continue
            # noise-adaptive smoothing: drone tracks are smooth, on-board perception tracks are jittery
            w0 = min(SG_WIN, n if n % 2 else n - 1)
            sig = float(np.hypot(np.std(seg.x.values - _sg(seg.x.values, w0)), np.std(seg.y.values - _sg(seg.y.values, w0))))
            want = SG_WIN if sig < NOISE_LO else 21 if sig < NOISE_HI else 31
            win = min(want, n if n % 2 else n - 1)
            if want > SG_WIN:
                fixes.append(f"noisy_track_smoothed(w={win},sigma={sig:.2f})")
            xs, ys = _sg(seg.x.values, win), _sg(seg.y.values, win)
            vx, vy = _sg(seg.x.values, win, 1), _sg(seg.y.values, win, 1)
            v = np.hypot(vx, vy)
            a_lon = _sg(v, win, 1) if n >= 5 else np.zeros(n)
            # --- heading
            yaw_v = np.arctan2(vy, vx)
            moving = v > 2.0
            yaw_in = seg.yaw.values.astype(float)
            if typ == PED or np.isnan(yaw_in).mean() > 0.5:
                yaw = _hold_heading(yaw_v, v)
                if typ != PED:
                    fixes.append("yaw_from_motion")
            else:
                yaw = np.where(np.isnan(yaw_in), _hold_heading(yaw_v, v), yaw_in)
                incons = moving & (np.abs(wrap(yaw - yaw_v)) > np.radians(60))
                if moving.sum() and incons.sum() > 0.3 * moving.sum():
                    yaw = _hold_heading(yaw_v, v)
                    fixes.append("yaw_from_motion(inconsistent)")
                elif incons.any():
                    yaw = np.where(incons, yaw_v, yaw)
                    fixes.append(f"yaw_frames_fixed x{int(incons.sum())}")
            # --- 180 deg heading flips (front/back ambiguity of perception boxes): a vehicle cannot turn > 120 deg
            #     between two frames -> add pi to restore continuity, then orient the whole track along its motion
            if typ != PED:
                d = wrap(np.diff(yaw))
                flip = np.abs(d) > np.radians(120)
                if flip.any():
                    k = np.cumsum(np.r_[0, flip.astype(int)]) % 2
                    yaw = wrap(yaw + np.pi * k)
                    if moving.sum() and (np.abs(wrap(yaw - yaw_v))[moving] > np.pi / 2).mean() > 0.5:
                        yaw = wrap(yaw + np.pi)
                    fixes.append(f"yaw_flip_fixed x{int(flip.sum())}")
            # --- plausibility
            # hard: speed above the type limit (positions inconsistent) -> drop the actor if frequent
            # soft: |acc| / yaw-rate spikes (derivative noise) -> frames unusable for detectors, actor kept
            hard = v > V_MAX.get(typ, 45)
            if typ == PED and hard.mean() > BAD_FRAC:
                # sustained 'pedestrian' speed of a cyclist -> most likely a mislabelled rider: keep, relabel, flag
                mv = v[v > 1.0]
                if len(mv) and 3.0 < np.median(mv) <= V_MAX["bicycle"]:
                    typ = "bicycle"
                    seg = seg.assign(type=typ)
                    fixes.append(f"relabel_ped_to_bicycle(v50={np.median(mv):.1f})")
                    hard = v > V_MAX[typ]
            if hard.mean() > BAD_FRAC:
                reasons.append(f"speed_implausible({hard.mean():.0%})")
                report.append(dict(base, aid=aid, n_out=0, status="dropped", reasons=";".join(reasons), fixes=";".join(fixes)))
                continue
            soft = np.abs(a_lon) > A_MAX.get(typ, A_MAX_DEFAULT)
            if typ != PED:
                yr = np.abs(np.gradient(np.unwrap(yaw), DT))
                soft |= (yr > YAW_RATE_MAX) & (v > 3.0)
            bad = hard | soft
            if soft.mean() > BAD_FRAC:
                fixes.append(f"noisy_kinematics({soft.mean():.0%} frames unusable)")
            elif bad.any():
                fixes.append(f"bad_frames_flagged x{int(bad.sum())}")
            parked = typ != PED and v.max() < 1.0
            if parked:
                fixes.append("parked")
            # --- footprint
            L, W = np.nanmedian(seg.length.values) if seg.length.notna().any() else np.nan, \
                np.nanmedian(seg.width.values) if seg.width.notna().any() else np.nan
            rng = DIM_RANGE.get(typ)
            if np.isnan(L) or np.isnan(W):
                L, W = DEFAULT_DIMS[typ]
                fixes.append("dims_default")
            elif not (0.2 <= L <= 20.0 and 0.2 <= W <= 4.0 and W <= L * 1.6):
                fixes.append(f"dims_fixed_impossible({L:.1f}x{W:.1f})")      # physically impossible -> default
                L, W = DEFAULT_DIMS[typ]
            elif rng and not (rng[0] <= L <= rng[1] and rng[2] <= W <= rng[3]):
                fixes.append(f"type_size_mismatch({typ} {L:.1f}x{W:.1f})")    # keep measured size, flag the label
            edge = np.zeros(n, bool)
            edge[:EDGE] = True
            edge[-EDGE:] = True
            out = seg.assign(aid=aid, x=xs, y=ys, yaw=yaw, v=v, vx=vx, vy=vy, a_lon=a_lon, length=L, width=W,
                             ok=~bad, edge=edge, parked=parked, pos_noise=round(sig, 3))
            segs_out.append(out)
            report.append(dict(base, aid=aid, n_out=n, status="kept", reasons="", fixes=";".join(fixes)))
    clean = pd.concat(segs_out, ignore_index=True) if segs_out else pd.DataFrame()
    if len(clean):
        clean, report = _ghosts(clean, report)
    return clean, report


def _hold_heading(yaw_v, v, vmin=0.5):
    """motion heading, held constant while (almost) stationary"""
    yaw = yaw_v.copy()
    good = v >= vmin
    if not good.any():
        return np.zeros_like(yaw)
    idx = np.where(good, np.arange(len(yaw)), -1)
    idx = np.maximum.accumulate(idx)
    first = np.argmax(good)
    idx[idx < 0] = first
    return yaw[idx]


def _kind(t):
    return "ped" if t == PED else "two" if t in ("motorcycle", "bicycle") else "veh"


def _ghosts(clean, report):
    """Drop the shorter of two co-located tracks (duplicate detections), and pedestrians riding on 2/3-wheelers."""
    agents = clean[~clean.type.isin(NON_AGENT)]
    life = agents.groupby("aid").size()
    typ = agents.groupby("aid").type.first()
    close = collections.Counter()
    rmax = max(GHOST_R.values())
    for f, g in agents.groupby("f"):
        if len(g) < 2:
            continue
        pts = g[["x", "y"]].values
        ids = g.aid.values
        kinds = [_kind(t) for t in g.type.values]
        for i, j in cKDTree(pts).query_pairs(rmax):
            ki, kj = kinds[i], kinds[j]
            d = np.hypot(*(pts[i] - pts[j]))
            if ki == kj:
                r = GHOST_R[ki]
            elif "ped" in (ki, kj) and ({ki, kj} - {"ped"}) <= {"two", "veh"} and \
                    typ[ids[j if ki == "ped" else i]] in ("motorcycle", "bicycle", "tricycle"):
                r = GHOST_R["rider"]
            else:
                continue
            if d < r:
                close[tuple(sorted((ids[i], ids[j])))] += 1
    drop = {}
    for (a, b), c in close.items():
        if c < GHOST_MIN_FRAMES:
            continue
        ta, tb = typ[a], typ[b]
        if PED in (ta, tb) and ta != tb:          # rider detected as pedestrian
            victim, why = (a if ta == PED else b), "rider_as_pedestrian"
        else:
            victim, why = (a if life[a] <= life[b] else b), "ghost_duplicate"
        if c >= GHOST_FRAC * life[victim] and victim not in drop:
            other = b if victim == a else a
            drop[victim] = f"{why}(of {other}, {c} frames)"
    if drop:
        clean = clean[~clean.aid.isin(drop)]
        for r in report:
            if r["aid"] in drop and r["status"] == "kept":
                r.update(status="dropped", reasons=drop[r["aid"]], n_out=0)
    return clean, report
