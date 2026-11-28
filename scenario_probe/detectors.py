"""Rule-based detectors on cleaned tracks. Any motor vehicle can be the subject - not only the ego.

Definitions (all geometry is expressed in the SUBJECT vehicle's body frame: lon = forward, lat = left)
  hard_braking       subject decelerates a_lon <= HB_A for >= HB_MIN frames, starting speed >= HB_V0 and a real
                     speed drop >= HB_DV within the event (+0.5 s); frames at track edges / implausible frames ignored.
  cut_in             LANE-FREE, any angle (decisions 2026-11-26): cutter C cuts in front of the subject = C comes from
                     outside into the path the subject actually drives, ahead of it, close (THW <= 2 s). Geometry in
                     path coordinates (s along / d across the subject's own trajectory, so curves and roundabouts
                     work): C is clear of the path (|d| >= half widths + 0.3 m) beside or ahead of the subject, then
                     within 4 s enters it (lateral overlap >= 1/3 of the narrower vehicle, bumper gap >= 0, THW <= 2 s,
                     subject >= 2 m/s) after a lateral move >= max(1 m, 0.8 x half widths), from any angle.
                     cut_type = what C does next: 'merge' (stays ahead in the path, aligned <= 20 deg, >= 1 s: lane
                     change, merge, roundabout entry), 'cross' (goes through to the other side: diagonal or
                     perpendicular crossing in front), 'enter' (in the path >= 0.5 s then back out on the same side);
                     a brief touch (< 0.5 s, not crossing) is rejected.
                     Attribution (the move must be C's, not the subject's): the subject keeps its own course from 2 s
                     before the approach to 1 s after (ONE circle / line within 0.8 m: steady circulating in a
                     roundabout passes, starting a turn / lane change does not); the subject does not turn > 10 deg more
                     than C (subject turning / exiting a roundabout in behind C); the subject does not move sideways
                     towards C > 1 m and > C's own move + 0.5 m (each in its own frame: subject changing lane into C).
                     Output adds cut_type, lateral_move_m, entry_angle_deg, subject_turn_deg, subject_lat_toward_m.
  pedestrian_crossing  a pedestrian crosses in front of a vehicle = crosses the path the vehicle actually drives,
                     before the vehicle gets there (PET <= 4 s) - see pedestrian_crossing(). NOT tied to crosswalks.
"""
import numpy as np
import pandas as pd
from .common import MOTOR, PED, wrap, to_frame

HB_A, HB_MIN, HB_V0, HB_DV = -3.0, 5, 4.0, 2.0
PC_LATSPD, PC_MARGIN = 0.4, 0.5


def _pairs(c, subj_mask, oth_mask, lon_lo, lon_hi, lat_max, same_dir=None):
    """All (subject, other) pairs per frame satisfying a coarse spatial filter. Vectorised per frame."""
    c = c.sort_values("f")
    S, O = c[subj_mask.loc[c.index]], c[oth_mask.loc[c.index]]
    cols = ["aid", "x", "y", "yaw", "v", "vx", "vy", "length", "width", "ok", "edge"]
    s_by_f = {f: g[cols].to_numpy() for f, g in S.groupby("f")}
    rows = []
    for f, g in O.groupby("f"):
        s = s_by_f.get(f)
        if s is None:
            continue
        o = g[cols].to_numpy()
        lon, lat = to_frame(o[None, :, 1].astype(float), o[None, :, 2].astype(float),
                            s[:, None, 1].astype(float), s[:, None, 2].astype(float), s[:, None, 3].astype(float))
        m = (lon >= lon_lo) & (lon <= lon_hi) & (np.abs(lat) <= lat_max) & (s[:, None, 0] != o[None, :, 0])
        dyaw = wrap(o[None, :, 3].astype(float) - s[:, None, 3].astype(float))
        if same_dir is not None:
            m &= np.abs(dyaw) < same_dir
        si, oi = np.nonzero(m)
        if len(si):
            rows.append(pd.DataFrame({
                "s": s[si, 0], "o": o[oi, 0], "f": f, "lon": lon[si, oi], "lat": lat[si, oi], "dyaw": dyaw[si, oi],
                "s_x": s[si, 1].astype(float), "s_y": s[si, 2].astype(float),
                "o_x": o[oi, 1].astype(float), "o_y": o[oi, 2].astype(float),
                "s_yaw": s[si, 3].astype(float), "s_v": s[si, 4].astype(float), "o_v": o[oi, 4].astype(float),
                "o_vx": o[oi, 5].astype(float), "o_vy": o[oi, 6].astype(float),
                "s_L": s[si, 7].astype(float), "s_W": s[si, 8].astype(float), "o_L": o[oi, 7].astype(float),
                "ok": (s[si, 9] & o[oi, 9]).astype(bool)}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def hard_braking(c, log_id):
    ev = []
    veh = c[c.type.isin(MOTOR)]
    for aid, g in veh.groupby("aid"):
        g = g.sort_values("f")
        a, v, f = g.a_lon.values, g.v.values, g.f.values
        cond = (a <= HB_A) & g.ok.values & ~g.edge.values
        if cond.sum() < HB_MIN:
            continue
        # runs of consecutive True, merging runs separated by < HB_MIN frames
        idx = np.nonzero(cond)[0]
        runs, start, prev = [], idx[0], idx[0]
        for i in idx[1:]:
            if i - prev > HB_MIN:
                runs.append((start, prev)); start = i
            prev = i
        runs.append((start, prev))
        for s, e in runs:
            if cond[s:e + 1].sum() < HB_MIN or v[s] < HB_V0:
                continue
            e2 = min(e + 5, len(v) - 1)
            dv = v[s] - v[e2]
            if dv < HB_DV:
                continue
            # derivative-free confirmation: mean speed from travelled distance 1 s before onset vs 1 s after the end
            xs, ys = g.x.values, g.y.values
            b0, a1 = max(0, s - 10), min(len(v) - 1, e + 10)
            if s - b0 < 5 or a1 - e < 5:
                continue
            v_before = np.hypot(np.diff(xs[b0:s + 1]), np.diff(ys[b0:s + 1])).sum() / ((s - b0) * 0.1)
            v_after = np.hypot(np.diff(xs[e:a1 + 1]), np.diff(ys[e:a1 + 1])).sum() / ((a1 - e) * 0.1)
            if v_before - v_after < HB_DV:
                continue
            ev.append(dict(log_id=log_id, event="hard_braking", subject=aid, subject_type=g.type.iloc[0],
                           subject_is_ego=bool(g.is_ego.iloc[0]), other=None, other_type=None,
                           f_start=int(f[s]), f_key=int(f[s + int(np.argmin(a[s:e + 1]))]), f_end=int(f[e]),
                           v_start=round(float(v[s]), 2), v_end=round(float(v[e2]), 2), a_min=round(float(a[s:e + 1].min()), 2),
                           dv=round(float(dv), 2), subject_pos_noise=float(g.pos_noise.iloc[0])))
    # follower at braking onset (the actor most affected; useful as alternative "ego" for the scenario)
    if ev:
        for e in ev:
            at = c[(c.f == e["f_start"]) & c.type.isin(MOTOR)]
            sub = at[at.aid == e["subject"]]
            if sub.empty:
                continue
            sx, sy, syaw = sub[["x", "y", "yaw"]].iloc[0]
            lon, lat = to_frame(at.x.values, at.y.values, sx, sy, syaw)
            gap_all = -lon - (sub.length.iloc[0] + at.length.values) / 2
            m = (gap_all > 0) & (lon > -40) & (np.abs(lat) < 1.5) & (np.abs(wrap(at.yaw.values - syaw)) < np.radians(30))
            if m.any():
                k = np.argmax(np.where(m, lon, -np.inf))
                gap = -lon[k] - (sub.length.iloc[0] + at.length.values[k]) / 2
                e.update(other=at.aid.values[k], other_type=at.type.values[k], gap_m=round(float(gap), 2),
                         thw_s=round(float(gap / max(at.v.values[k], 0.1)), 2))
    return ev


CI_NEAR_LAT, CI_LOOKBACK, CI_SEARCH, CI_HORIZON, CI_EXT = 4.0, 40, 30, 70, 80.0
CI_IN_FRAC, CI_MOVE_FRAC = 1 / 3, 0.8
CI_OUT_M, CI_IN_M, CI_MOVE, CI_ALIGN, CI_AFTER, CI_SUBJ_DEV, CI_THW, CI_PRE = 0.3, 0.0, 1.0, np.radians(20), 10, 0.8, 2.0, 20
CI_TURN_MARGIN, CI_V_MIN = np.radians(10), 2.0
CI_POST, CI_ENTER_MIN, CI_SUBJ_TOW, CI_ATTR_MARGIN = 30, 5, 1.0, 0.5   # 3 s after entry, 0.5 s, m, m
CI_REJECT = {}          # rejection reason counts of the last cut_in() call (diagnostics)


def _fit_dev(P):
    """max distance of points P (n,2) to their best-fitting circle or straight line (whichever fits better)"""
    if len(P) < 4:
        return 0.0
    q = P - P.mean(0)
    _, _, vt = np.linalg.svd(q, full_matrices=False)
    dev_line = np.abs(q @ vt[1]).max()
    A = np.c_[q, np.ones(len(q))]
    sol, *_ = np.linalg.lstsq(A, -(q ** 2).sum(1), rcond=None)
    cx, cy = -sol[0] / 2, -sol[1] / 2
    r2 = cx ** 2 + cy ** 2 - sol[2]
    dev_circ = np.abs(np.hypot(q[:, 0] - cx, q[:, 1] - cy) - np.sqrt(r2)).max() if r2 > 0 else np.inf
    return float(min(dev_line, dev_circ))


def _project_many(P, scum, Q, lo, hi):
    """project points Q (m,2) onto polyline P, point k only onto segments overlapping [lo[k], hi[k]]
       -> s (m,), signed d (m,) (left of the path +), tangent angle (m,); NaN where no segment qualifies"""
    a, ab = P[:-1], np.diff(P, axis=0)
    l2 = np.maximum((ab ** 2).sum(1), 1e-9)
    rel = Q[:, None, :] - a[None]
    t = np.clip((rel * ab[None]).sum(2) / l2[None], 0, 1)
    pr = a[None] + t[..., None] * ab[None]
    dist = np.hypot(Q[:, None, 0] - pr[..., 0], Q[:, None, 1] - pr[..., 1])
    allowed = (scum[1:][None] >= lo[:, None]) & (scum[:-1][None] <= hi[:, None])
    dist = np.where(allowed, dist, np.inf)
    m = np.argmin(dist, axis=1)
    r = np.arange(len(Q))
    dm = dist[r, m]
    cross = ab[m, 0] * rel[r, m, 1] - ab[m, 1] * rel[r, m, 0]
    s = scum[m] + t[r, m] * np.sqrt(l2[m])
    bad = ~np.isfinite(dm)
    return (np.where(bad, np.nan, s), np.where(bad, np.nan, np.sign(cross) * dm),
            np.where(bad, np.nan, np.arctan2(ab[m, 1], ab[m, 0])))


class _Track:
    """per-actor arrays indexed by frame (QA tracks are gap-free)"""
    def __init__(self, g):
        g = g.sort_values("f")
        self.f0, self.f1 = int(g.f.iloc[0]), int(g.f.iloc[-1])
        self.xy = g[["x", "y"]].to_numpy(float)
        self.yaw, self.v, self.ok = g.yaw.to_numpy(float), g.v.to_numpy(float), g.ok.to_numpy(bool)
        self.L, self.W = float(g.length.iloc[0]), float(g.width.iloc[0])
        self.contig = len(g) == self.f1 - self.f0 + 1

    def idx(self, frames):
        frames = np.asarray(frames)
        ok = (frames >= self.f0) & (frames <= self.f1)
        return np.where(ok, frames - self.f0, -1)


def half_len_of(S, O):
    return (S.L + O.L) / 2


def _cut_in_check(J, K, d, gap, ang, fin, out, iS, iO, S, O, hw, d_in, no):
    """checks of one path entry at index J (arrays over contiguous frames K)
       -> (i, thw, subject idx, subject lateral move towards the cutter, cut_type) or None"""
    ci = np.nonzero(out[:J] & (K[:J] >= K[J] - CI_LOOKBACK))[0]       # clear-of-path frames in the last 4 s
    if not len(ci):
        no("not_clear_before"); return None
    side = np.sign(d[ci[-1]])                                          # side it enters from
    ci = ci[np.sign(d[ci]) == side]
    i = ci[np.argmax(np.abs(d[ci]))]                                   # start of the approach = furthest from path
    if abs(d[i]) - abs(d[J]) < max(CI_MOVE, CI_MOVE_FRAC * hw):
        no("small_lateral_move"); return None
    if S.v[iS[J]] < CI_V_MIN:
        no("subject_slow"); return None
    thw = gap[J] / max(S.v[iS[J]], 0.1)
    if thw > CI_THW:
        no("thw"); return None
    # what the cutter does after entering (any of these is a cut-in; a brief touch of the path is not):
    #   merge = stays ahead in the path, aligned with it, >= 1 s      (lane change, merge, roundabout entry)
    #   cross = passes through to the other side of the path         (diagonal or perpendicular crossing in front)
    #   enter = in the path >= 0.5 s, then back out on the same side  (swerve in front and out)
    a = slice(J, min(J + CI_POST + 1, len(K)))
    inp_a = fin[a] & (np.abs(d[a]) <= d_in + CI_OUT_M) & (gap[a] >= 0)
    good = inp_a & (ang[a] <= CI_ALIGN)

    def longest(m):
        run = best = 0
        for x in m:
            run = run + 1 if x else 0
            best = max(best, run)
        return best

    crossed = fin[a] & (np.sign(d[a]) == -side) & (np.abs(d[a]) > d_in) & (gap[a] >= -half_len_of(S, O))
    if longest(good) >= CI_AFTER:
        cut_type = "merge"
    elif crossed.any():
        cut_type = "cross"
    elif longest(inp_a) >= CI_ENTER_MIN:
        cut_type = "enter"
    else:
        no("brief_touch"); return None
    # the subject keeps its own course (no lane change / swerve of its own) -> the lateral move is the cutter's
    move = abs(d[i]) - abs(d[J])
    # the cutter is the one that changes course: subject turning more than the cutter = the subject merges behind it
    e_ = min(J + CI_AFTER, len(K) - 1)
    turn_s = abs(wrap(S.yaw[iS[e_]] - S.yaw[iS[i]]))
    turn_o = abs(wrap(O.yaw[iO[e_]] - O.yaw[iO[i]]))
    if turn_s - turn_o > CI_TURN_MARGIN:
        no("subject_turns_more"); return None
    sf = np.arange(K[i], min(K[J] + CI_AFTER, S.f1) + 1) - S.f0
    sf_fit = np.arange(max(S.f0, K[i] - CI_PRE), min(K[J] + CI_AFTER, S.f1) + 1) - S.f0   # incl. 2 s before
    if _fit_dev(S.xy[sf_fit]) > CI_SUBJ_DEV:
        no("subject_manoeuvre"); return None
    # attribution: each vehicle's own lateral displacement TOWARDS the other one, from i to J, in its own frame at i
    # (cut-in = the cutter does the converging; the subject drifting / changing lane into the other's lane is not)
    sig = np.sign(d[i])                                                # side of the cutter, seen from the subject
    s_tow = sig * to_frame(S.xy[iS[J], 0], S.xy[iS[J], 1], S.xy[iS[i], 0], S.xy[iS[i], 1], S.yaw[iS[i]])[1]
    sig_o = np.sign(to_frame(S.xy[iS[i], 0], S.xy[iS[i], 1], O.xy[iO[i], 0], O.xy[iO[i], 1], O.yaw[iO[i]])[1])
    o_tow = sig_o * to_frame(O.xy[iO[J], 0], O.xy[iO[J], 1], O.xy[iO[i], 0], O.xy[iO[i], 1], O.yaw[iO[i]])[1]
    if s_tow > CI_SUBJ_TOW and s_tow > o_tow + CI_ATTR_MARGIN:
        no("subject_moved_more"); return None
    return i, thw, sf, float(s_tow), cut_type


def cut_in(c, log_id):
    rej = CI_REJECT
    rej.clear()
    motor = c.type.isin(MOTOR)
    # coarse candidates: the other vehicle somewhere ahead and near the subject's heading line (body frame)
    p = _pairs(c, motor & (c.v > 2.0), motor & (c.v > 1.0), -15, 60, 15.0)
    if p.empty:
        return []
    p["near"] = (p.lon > 0) & (p.lat.abs() <= CI_NEAR_LAT) & p.ok
    p = p[p.groupby(["s", "o"]).near.transform("any")]
    if p.empty:
        return []
    tr = {a: _Track(g) for a, g in c[motor].groupby("aid")}
    ego = c.groupby("aid").is_ego.first()
    typ = c.groupby("aid").type.first()
    ev = []

    def no(r):
        rej[r] = rej.get(r, 0) + 1

    for (s, o), g in p.groupby(["s", "o"]):
        S, O = tr[s], tr[o]
        if not (S.contig and O.contig):
            no("gappy_track"); continue
        hw, half_len = (S.W + O.W) / 2, (S.L + O.L) / 2
        f_near = np.sort(g.f.values[g.near.values])
        brk = np.nonzero(np.diff(f_near) > 1)[0]
        runs = zip(f_near[np.r_[0, brk + 1]], f_near[np.r_[brk, len(f_near) - 1]])
        for r0, r1 in runs:
            # subject path = its own trajectory around the run + straight extension along its last heading
            fr = np.arange(max(S.f0, r0 - CI_LOOKBACK - 5), min(S.f1, r1 + CI_HORIZON) + 1)
            if len(fr) < 10:
                no("short_subject"); continue
            P = S.xy[fr - S.f0]
            yl = S.yaw[fr[-1] - S.f0]
            P = np.vstack([P, P[-1] + CI_EXT * np.array([np.cos(yl), np.sin(yl)])])
            scum = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
            K = np.arange(r0 - CI_LOOKBACK, r1 + 2 * CI_AFTER + 1)
            iS, iO = S.idx(K), O.idx(K)
            have = (iS >= 0) & (iO >= 0) & (K >= fr[0]) & (K <= fr[-1])
            K, iS, iO = K[have], iS[have], iO[have]
            if len(K) < CI_AFTER:
                no("short_overlap"); continue
            ss = scum[K - fr[0]]
            sc, d, tang = _project_many(P, scum, O.xy[iO], ss - 15, ss + 70)
            gap = sc - ss - half_len
            ang = np.abs(wrap(O.yaw[iO] - tang))
            okk = S.ok[iS] & O.ok[iO]
            fin = np.isfinite(d)
            d_in = hw - min(S.W, O.W) * CI_IN_FRAC                    # >= 1/3 of the narrower vehicle overlaps
            inp = fin & (np.abs(d) <= d_in) & (gap >= 0) & okk
            out = fin & (np.abs(d) >= hw + CI_OUT_M) & (gap >= -2 * half_len) & okk
            entries = np.nonzero(inp & ~np.r_[False, inp[:-1]] & (K >= r0 - 5) & (K <= r1))[0]
            if not len(entries):
                no("never_in_path"); continue
            for J in entries:
                ok_ev = _cut_in_check(J, K, d, gap, ang, fin, out, iS, iO, S, O, hw, d_in, no)
                if ok_ev is None:
                    continue
                i, thw, sf, subj_conv, cut_type = ok_ev
                b = slice(J, min(J + 31, len(K)))
                relv = S.v[iS[b]] - O.v[iO[b]] * np.cos(ang[b])
                ttc = np.where(relv > 0.1, gap[b] / np.maximum(relv, 0.1), np.inf)
                turn = abs(wrap(S.yaw[sf[-1]] - S.yaw[sf[0]]))
                ev.append(dict(log_id=log_id, event="cut_in", cut_type=cut_type, subject=s, subject_type=typ[s],
                               subject_is_ego=bool(ego[s]), other=o, other_type=typ[o], other_is_ego=bool(ego[o]),
                               f_start=int(K[i]), f_key=int(K[J]), f_end=int(K[J] + CI_AFTER),
                               v_start=round(float(S.v[iS[J]]), 2), v_other=round(float(O.v[iO[J]]), 2),
                               gap_m=round(float(gap[J]), 2), thw_s=round(float(thw), 2),
                               ttc_min_s=round(float(np.min(ttc)), 2) if np.isfinite(np.min(ttc)) else None,
                               from_side="left" if d[i] > 0 else "right",
                               lateral_move_m=round(float(abs(d[i]) - abs(d[J])), 2),
                               entry_angle_deg=round(float(np.degrees(ang[i])), 1),
                               subject_turn_deg=round(float(np.degrees(turn)), 1),
                               subject_lat_toward_m=round(float(subj_conv), 2)))
                no("ACCEPTED")
                break                                    # one cut-in per pair and approach
    return ev


PC_PET_MAX, PC_ANGLE, PC_DMAX, PC_STOP_AHEAD = 4.0, np.radians(30), 40.0, 6.0


def _seg_intersections(P, V):
    """P: (n,2), V: (m,2) polylines. Returns arrays (i, j, u, w): P segment i at fraction u meets V segment j at w."""
    p0, p1 = P[:-1], P[1:]
    v0, v1 = V[:-1], V[1:]
    r = p1 - p0
    s = v1 - v0
    qp = v0[None, :, :] - p0[:, None, :]
    rxs = r[:, None, 0] * s[None, :, 1] - r[:, None, 1] * s[None, :, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = (qp[..., 0] * s[None, :, 1] - qp[..., 1] * s[None, :, 0]) / rxs
        w = (qp[..., 0] * r[:, None, 1] - qp[..., 1] * r[:, None, 0]) / rxs
    hit = (np.abs(rxs) > 1e-9) & (u >= 0) & (u < 1) & (w >= 0) & (w < 1)
    i, j = np.nonzero(hit)
    return i, j, u[i, j], w[i, j]


def pedestrian_crossing(c, log_id):
    """A pedestrian crosses the path a vehicle is about to drive, in front of it.
    moving subject : ped trajectory intersects the subject's ACTUAL trajectory, the ped passes the conflict point
                     first and the vehicle reaches it 0 < PET <= 4 s later; transversal (>= 30 deg); the vehicle is
                     present when the ped passes and <= 40 m (along its path) away.
    stopped subject: vehicle (v < 0.5 m/s) does not move through within PET, ped passes its centre line
                     <= 6 m in front of the bumper coming from outside its corridor -> reported separately."""
    motor = c.type.isin(MOTOR)
    p = _pairs(c, motor, c.type == PED, 0, 45, 10.0)
    if p.empty:
        return []
    ego = c.groupby("aid").is_ego.first()
    typ = c.groupby("aid").type.first()
    tr = {aid: g.sort_values("f") for aid, g in c[motor | (c.type == PED)].groupby("aid")}
    ev = []
    for (s, o), g in p.groupby(["s", "o"]):
        V, P = tr[s], tr[o]
        fa, fb = g.f.min(), g.f.max()
        Pw = P[(P.f >= fa - 30) & (P.f <= fb + 30) & P.ok]
        Vw = V[(V.f >= fa - 10) & (V.f <= fb + 10 + int(PC_PET_MAX / 0.1) + 40)]
        found = None
        if len(Pw) >= 2 and len(Vw) >= 2:
            i, j, u, w = _seg_intersections(Pw[["x", "y"]].values, Vw[["x", "y"]].values)
            pf, vf = Pw.f.values, Vw.f.values
            for k in np.argsort(i + u):                                     # earliest pedestrian time first
                ii, jj = i[k], j[k]
                if pf[ii + 1] - pf[ii] != 1 or vf[jj + 1] - vf[jj] != 1:
                    continue
                tp = pf[ii] + u[k]
                tv = vf[jj] + w[k]
                pet = (tv - tp) * 0.1
                if not (0 < pet <= PC_PET_MAX):
                    continue
                dp = Pw[["x", "y"]].values[ii + 1] - Pw[["x", "y"]].values[ii]
                dv = Vw[["x", "y"]].values[jj + 1] - Vw[["x", "y"]].values[jj]
                ang = abs(wrap(np.arctan2(dp[1], dp[0]) - np.arctan2(dv[1], dv[0])))
                if min(ang, np.pi - ang) < PC_ANGLE:
                    continue
                at = Vw[Vw.f == int(round(tp))]
                if at.empty or not at.ok.iloc[0]:
                    continue                                                 # vehicle not (validly) there yet
                seg = Vw[(Vw.f >= int(round(tp))) & (Vw.f <= vf[jj])]
                path = float(np.hypot(np.diff(seg.x), np.diff(seg.y)).sum()) if len(seg) > 1 else 0.0
                gap = path - at.length.iloc[0] / 2
                if gap <= 0 or path > PC_DMAX:
                    continue
                v_s = float(at.v.iloc[0])
                vp = Pw.v.values[ii]
                if vp < PC_LATSPD:
                    continue
                found = dict(f_key=int(round(tp)), v_start=round(v_s, 2), v_other=round(float(vp), 2), gap_m=round(gap, 2),
                             pet_s=round(pet, 2), crossing_angle_deg=round(float(np.degrees(min(ang, np.pi - ang))), 1),
                             category="path_conflict")
                break
        if found is None and not V.parked.iloc[0]:
            # temporarily stopped vehicle (not a parked one): ped passes just in front of the bumper
            h = g.sort_values("f")
            h = h[(h.s_v < 0.5) & h.ok]
            ahead = h.lon.values - h.s_L.values / 2
            lat, f = h.lat.values, h.f.values
            flips = np.nonzero((np.sign(lat[:-1]) != np.sign(lat[1:])) & (np.diff(f) == 1) &
                               (ahead[1:] > 0) & (ahead[1:] <= PC_STOP_AHEAD))[0]
            for k in flips:
                lo = max(0, k - 30)
                if f[k] - f[lo] == k - lo and (np.abs(lat[lo:k + 1]) >= h.s_W.values[k] / 2 + PC_MARGIN).any():
                    found = dict(f_key=int(f[k + 1]), v_start=round(float(h.s_v.values[k + 1]), 2),
                                 v_other=round(float(np.hypot(h.o_vx.values[k + 1], h.o_vy.values[k + 1])), 2),
                                 gap_m=round(float(ahead[k + 1]), 2), pet_s=None, crossing_angle_deg=None,
                                 category="stopped_vehicle")
                    break
        if found:
            ev.append(dict(log_id=log_id, event="pedestrian_crossing", subject=s, subject_type=typ[s],
                           subject_is_ego=bool(ego[s]), other=o, other_type="pedestrian",
                           f_start=found["f_key"] - 30, f_end=found["f_key"] + 40, **found))
    return ev


DETECTORS = {"hard_braking": hard_braking, "cut_in": cut_in, "pedestrian_crossing": pedestrian_crossing}
