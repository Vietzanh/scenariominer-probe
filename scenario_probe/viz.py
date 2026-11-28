"""Event snapshots in the subject's body frame (subject at origin, heading +x) for visual verification."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from .common import to_frame


def _box(ax, x, y, yaw, L, W, **kw):
    c, s = np.cos(yaw), np.sin(yaw)
    pts = np.array([[L / 2, W / 2], [L / 2, -W / 2], [-L / 2, -W / 2], [-L / 2, W / 2]])
    R = np.array([[c, -s], [s, c]])
    ax.add_patch(Polygon(pts @ R.T + [x, y], closed=True, **kw))


def plot_events(events, tracks, path, title):
    n = len(events)
    if n == 0:
        return
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 4.6 * rows), squeeze=False)
    for ax, (_, e) in zip(axes.ravel(), events.iterrows()):
        t = tracks[tracks.log_id == e.log_id]
        f0, f1 = e.f_start - 20, e.f_end + 20
        w = t[(t.f >= f0) & (t.f <= f1)]
        sk = t[(t.aid == e.subject) & (t.f == e.f_key)]
        if sk.empty:
            continue
        ox, oy, oyaw = sk[["x", "y", "yaw"]].iloc[0]
        lon, lat = to_frame(w.x.values, w.y.values, ox, oy, oyaw)
        w = w.assign(lon=lon, lat=lat, ryaw=w.yaw.values - oyaw)
        near = w[(w.lon.abs() < 60) & (w.lat.abs() < 30) & ~w.aid.isin([e.subject, e.other])]
        for aid, g in near.groupby("aid"):
            ax.plot(g.lon, g.lat, color="0.8", lw=0.8)
        for aid, col in ((e.subject, "tab:blue"), (e.other, "tab:red")):
            g = w[w.aid == aid].sort_values("f")
            if g.empty:
                continue
            ax.plot(g.lon, g.lat, color=col, lw=1.6)
            ax.plot(g.lon.iloc[0], g.lat.iloc[0], "o", color=col, ms=4)
            k = g[g.f == e.f_key]
            if not k.empty:
                r = k.iloc[0]
                _box(ax, r.lon, r.lat, r.ryaw, r.length, r.width, fc=col, alpha=0.45, ec=col)
            for ff, ls in ((e.f_start, ":"),):
                k2 = g[g.f == ff]
                if not k2.empty:
                    r = k2.iloc[0]
                    _box(ax, r.lon, r.lat, r.ryaw, r.length, r.width, fill=False, ec=col, ls=ls)
        ax.set_aspect("equal")
        ax.set_xlim(-25, 45)
        ax.set_ylim(-15, 15)
        ax.grid(alpha=0.3)
        info = {k: e[k] for k in ("v_start", "a_min", "dv", "gap_m", "thw_s", "ttc_min_s", "pet_s", "v_other", "category") if k in e and e[k] == e[k] and e[k] is not None}
        ax.set_title(f"{str(e.log_id)[:18]}  S={e.subject}({e.subject_type})"
                     + (f"  O={e.other}({e.other_type})" if e.other is not None and e.other == e.other else "")
                     + "\n" + ", ".join(f"{k}={v}" for k, v in info.items()), fontsize=8)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle(title + "   (subject frame at key time: blue=subject, red=other, dotted=start)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)
