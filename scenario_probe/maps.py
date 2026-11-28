"""Road geometry -> OpenDRIVE (.xodr) for visual replay in esmini.

Each lane (lanelet / AV2 lane segment / crosswalk) becomes one OpenDRIVE road whose reference line is the lane's
centre line, with one lane on each side of half the lane width. Roads are NOT connected (no junction topology):
this is enough for trajectory replay with WorldPosition, not for lane-based OpenSCENARIO actions.
"""
import json, datetime
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np

K = 111319.49079327357   # SinD Lanelet2 maps store local metres as lat/lon around (0,0)
SIND_OSM = {"Tianjin": "map_relink_law_save.osm", "Chongqing": "NR_ll2.osm", "Changchun": "Changchun_Pudong.osm",
            "Xi'an": "Xi'an_Shanglin.osm"}


def _resample(p, n):
    p = np.asarray(p, float)
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    if d[-1] < 1e-6:
        return np.repeat(p[:1], n, axis=0)
    t = np.linspace(0, d[-1], n)
    return np.c_[np.interp(t, d, p[:, 0]), np.interp(t, d, p[:, 1])]


def lane_from_bounds(left, right, kind="driving"):
    """centre line + mean width from two boundary polylines"""
    n = max(len(left), len(right), 2) * 2
    L, R = _resample(left, n), _resample(right, n)
    if np.hypot(*(L[0] - R[-1])) + np.hypot(*(L[-1] - R[0])) < np.hypot(*(L[0] - R[0])) + np.hypot(*(L[-1] - R[-1])):
        R = R[::-1]                                     # boundaries stored in opposite directions
    c = (L + R) / 2
    w = float(np.median(np.hypot(*(L - R).T)))
    return dict(center=c, width=max(w, 0.5), kind=kind)


# ------------------------------------------------------------------ dataset specific map readers
def lanes_sind(root, log_id):
    city = log_id.split("/")[0]
    r = ET.parse(Path(root) / "SinD" / "Data" / city / SIND_OSM[city]).getroot()
    nodes = {n.get("id"): (float(n.get("lon")) * K, float(n.get("lat")) * K) for n in r.iter("node")}
    ways = {w.get("id"): [nodes[nd.get("ref")] for nd in w.iter("nd")] for w in r.iter("way")}
    lanes = []
    for rel in r.iter("relation"):
        tags = {t.get("k"): t.get("v") for t in rel.iter("tag")}
        if tags.get("type") != "lanelet":
            continue
        m = {x.get("role"): x.get("ref") for x in rel.iter("member")}
        if "left" in m and "right" in m and m["left"] in ways and m["right"] in ways:
            lanes.append(lane_from_bounds(ways[m["left"]], ways[m["right"]],
                                          "sidewalk" if tags.get("subtype") == "crosswalk" else "driving"))
    return lanes


def lanes_av2(root, log_id):
    m = json.load(open(Path(root) / "AV2 Motion" / log_id / f"log_map_archive_{log_id}.json"))
    lanes = []
    for ls in m["lane_segments"].values():
        L = [(p["x"], p["y"]) for p in ls["left_lane_boundary"]]
        R = [(p["x"], p["y"]) for p in ls["right_lane_boundary"]]
        lanes.append(lane_from_bounds(L, R, "driving" if ls["lane_type"] == "VEHICLE" else "biking"))
    for pc in m["pedestrian_crossings"].values():
        e1, e2 = pc["edge1"], pc["edge2"]
        lanes.append(lane_from_bounds([(e1[0]["x"], e1[0]["y"]), (e1[1]["x"], e1[1]["y"])],
                                      [(e2[0]["x"], e2[0]["y"]), (e2[1]["x"], e2[1]["y"])], "sidewalk"))
    return lanes


def lanes_amit(root, log_id, reach=75.0):
    """APPROXIMATE layout: AMIT has no lane map, only stop/exit lines per approach. Each approach becomes a straight
    road running outwards from the cross-section spanned by its stop line + exit line; plus one box for the junction."""
    f = Path(root) / "AMIT" / log_id.split("-")[0] / f"{log_id}_linemarking.csv"
    rows, block = {}, None
    for line in open(f, encoding="utf-8-sig"):
        p = [x.strip() for x in line.strip().split(",")]
        if p[0] in ("stopline", "exitline"):
            block = p[0]; continue
        if block and p[0] in "ABCD" and len(p) >= 5 and p[1]:
            # image metres (y down) -> y-up frame, same flip as loaders._amit_one
            rows.setdefault(p[0], []).append(np.array([[float(p[1]), -float(p[2])], [float(p[3]), -float(p[4])]]))
    mids = {d: np.vstack(v).mean(axis=0) for d, v in rows.items()}
    centre = np.mean(list(mids.values()), axis=0)
    lanes = []
    for d, segs in rows.items():
        pts = np.vstack(segs)
        axis = segs[0][1] - segs[0][0]
        axis /= np.linalg.norm(axis)
        proj = (pts - mids[d]) @ axis
        width = float(proj.max() - proj.min())
        out = mids[d] - centre
        out -= axis * (out @ axis)                       # direction perpendicular to the cross-section
        out /= np.linalg.norm(out)
        lanes.append(dict(center=np.array([mids[d], mids[d] + out * reach]), width=width, kind="driving"))
    if {"A", "C"} <= mids.keys() and {"B", "D"} <= mids.keys():
        lanes.append(dict(center=np.array([mids["A"], mids["C"]]), width=float(np.linalg.norm(mids["B"] - mids["D"])),
                          kind="driving"))
    return lanes


LANE_READERS = {"sind": lanes_sind, "av2": lanes_av2, "amit": lanes_amit}


def ground_plane(xs, ys, pad=15.0):
    """Datasets without any lane map (CityArtery processed data, VNTraffic): one wide flat 'road' under the whole
    scene so esmini has a ground surface. Visual only - no lanes, no topology."""
    x0, x1, y0, y1 = xs.min() - pad, xs.max() + pad, ys.min() - pad, ys.max() + pad
    yc = (y0 + y1) / 2
    return [dict(center=np.array([[x0, yc], [x1, yc]]), width=float(y1 - y0), kind="driving")]


def vrud_xodr(root, log_id):
    """VRUD ships a surveyed OpenDRIVE map per site (RoadRunner export) in the same local frame as the tracks:
    site19 -> 019.xodr, site22 -> 022.xodr. It is used as-is (no regeneration, no coordinate shift)."""
    site = log_id.split("/")[0]
    hits = sorted((Path(root) / "VRUD").glob(f"{site}-*/{site}/input/mapfiles/*.xodr"))
    if not hits:
        raise FileNotFoundError(f"no .xodr for {site} under VRUD/{site}-*/{site}/input/mapfiles/")
    return hits[0]


# ------------------------------------------------------------------ OpenDRIVE writer
def write_xodr(lanes, path, origin, bbox=None, name="scene"):
    """lanes: list of dict(center=(n,2), width, kind); origin subtracted from all coordinates; bbox (xmin,ymin,xmax,ymax)
    in shifted coordinates keeps only roads that touch the scene area."""
    ox, oy = origin
    root = ET.Element("OpenDRIVE")
    ET.SubElement(root, "header", revMajor="1", revMinor="4", name=name, version="1.0",
                  date=datetime.date.today().isoformat())
    rid = 0
    for ln in lanes:
        c = np.asarray(ln["center"], float) - [ox, oy]
        keep = np.r_[True, np.hypot(*np.diff(c, axis=0).T) > 0.05]
        c = c[keep]
        if len(c) < 2:
            continue
        if bbox is not None and not ((c[:, 0] > bbox[0]) & (c[:, 0] < bbox[2]) & (c[:, 1] > bbox[1]) & (c[:, 1] < bbox[3])).any():
            continue
        seg = np.diff(c, axis=0)
        lens = np.hypot(seg[:, 0], seg[:, 1])
        s = np.r_[0, np.cumsum(lens)]
        rid += 1
        road = ET.SubElement(root, "road", name=f"r{rid}", length=f"{s[-1]:.4f}", id=str(rid), junction="-1")
        ET.SubElement(road, "link")
        ET.SubElement(road, "type", s="0", type="town")
        pv = ET.SubElement(road, "planView")
        for k in range(len(seg)):
            g = ET.SubElement(pv, "geometry", s=f"{s[k]:.4f}", x=f"{c[k, 0]:.4f}", y=f"{c[k, 1]:.4f}",
                              hdg=f"{np.arctan2(seg[k, 1], seg[k, 0]):.6f}", length=f"{lens[k]:.4f}")
            ET.SubElement(g, "line")
        lanes_el = ET.SubElement(road, "lanes")
        sec = ET.SubElement(lanes_el, "laneSection", s="0")
        half = ln["width"] / 2
        mark = "solid" if ln["kind"] == "driving" else "none"
        for side, lid in (("left", "1"), ("right", "-1")):
            sd = ET.SubElement(sec, side)
            lane = ET.SubElement(sd, "lane", id=lid, type=ln["kind"], level="false")
            ET.SubElement(lane, "link")
            ET.SubElement(lane, "width", sOffset="0", a=f"{half:.3f}", b="0", c="0", d="0")
            ET.SubElement(lane, "roadMark", sOffset="0", type=mark, weight="standard", color="white", width="0.12")
            if side == "left":
                cen = ET.SubElement(sec, "center")
                cl = ET.SubElement(cen, "lane", id="0", type="none", level="false")
                ET.SubElement(cl, "roadMark", sOffset="0", type="none", weight="standard", color="white", width="0.12")
    # schema order: left, center, right -> rebuild sections in that order
    for sec in root.iter("laneSection"):
        kids = {k.tag: k for k in list(sec)}
        for k in list(sec):
            sec.remove(k)
        for tag in ("left", "center", "right"):
            sec.append(kids[tag])
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    return rid
