"""UIT-ADrone: hand-digitised road layout per site -> OpenDRIVE (.xodr).

The dataset ships no map. The drone looks straight down, so the clip's reference image (the frame all trajectories
are stabilised to, see uit.py) is a near-orthophoto with a known scale (m/px from the clip's *_prep.json).
Geometry is measured in PIXELS of that reference image (u right, v down) and converted with the same transform as
the trajectories: x = u*s, y = -v*s.

Each element becomes one OpenDRIVE road:
  - carriageway : one-way road, reference line on the LEFT edge (w.r.t. driving direction), lanes to the right
                  (right-hand traffic) -> lane widths measured from lane markings where visible
  - ring        : the roundabout, counter-clockwise arc around the central island (true <arc> geometry),
                  reference line = island kerb, circulating lanes outwards
  - median / crosswalk : rectangles (lane type 'median' / 'sidewalk', no markings)
Roads are NOT connected (no junction / lane links): enough for replay with WorldPosition and for visualisation,
not for lane-based OpenSCENARIO actions. Roads overlap in the open plaza around the island (as on the ground).

Limits: only what is inside the image is mapped (arms are cut at the image border); the map belongs to ONE clip's
reference frame - another clip of the same site needs a homography to this reference image first.
"""
import datetime, json
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PREP = ROOT / "processed" / "uit_prep"

# ---------------------------------------------------------------------------------------------------------------
# Digitised on processed/uit_prep/DJI_0141_ref.png (frame 0 of clip DJI_0141_0_2700), pixel coordinates.
# Site: through-about - divided east-west avenue passing both sides of a circular island + a wide north arm.
SITES = {
    "DJI_0141": {
        "ref_log": "DJI_0141_0_2700",
        "elements": [
            # avenue, northern carriageway, westbound: left edge = median side (v=555); lane markings at v~478, ~396
            dict(kind="carriageway", name="avenue_north_WB", p0=(1920, 555), p1=(0, 555), lanes_px=[77, 82, 91]),
            # avenue, southern carriageway, eastbound: from the median (v=768) to the image border (cut, >= 4 lanes)
            dict(kind="carriageway", name="avenue_south_EB", p0=(0, 768), p1=(1920, 768), lanes_px=[78, 78, 78, 78]),
            # north arm: southbound half x 490-940, northbound half x 1100-1555 (median nose at x 940-1100, v<15)
            dict(kind="carriageway", name="north_arm_SB", p0=(940, 0), p1=(940, 305), width_px=450),
            dict(kind="carriageway", name="north_arm_NB", p0=(1100, 305), p1=(1100, 0), width_px=455),
            # plaza between the two medians, west / east of the island (straight N<->S movements seen in the tracks)
            dict(kind="carriageway", name="plaza_west_SB", p0=(750, 555), p1=(750, 768), width_px=450),
            dict(kind="carriageway", name="plaza_east_NB", p0=(1125, 768), p1=(1125, 555), width_px=455),
            # roundabout: island kerb circle (Hough fit), 2 circulating lanes
            dict(kind="ring", name="roundabout", center=(938, 652), r_px=185, lanes_m=[3.3, 3.3]),
            # medians (grass islands) and zebra crossings
            dict(kind="rect", name="median_W", type="median", u=(0, 300), v=(560, 768)),
            dict(kind="rect", name="median_E", type="median", u=(1580, 1920), v=(550, 752)),
            dict(kind="rect", name="crosswalk_W_N", type="sidewalk", u=(175, 250), v=(330, 560)),
            dict(kind="rect", name="crosswalk_W_S", type="sidewalk", u=(175, 250), v=(780, 1065)),
            dict(kind="rect", name="crosswalk_E_N", type="sidewalk", u=(1610, 1690), v=(320, 550)),
            dict(kind="rect", name="crosswalk_E_S", type="sidewalk", u=(1605, 1680), v=(775, 1050)),
        ],
    },
}


def scale_of(log):
    return json.load(open(PREP / f"{log}_prep.json"))["scale_m_per_px"]


def site_of(log):
    for k, v in SITES.items():
        if v["ref_log"] == log:
            return k
    return None


def _m(p, s):
    return np.array([p[0] * s, -p[1] * s])


def build_roads(site):
    """site spec (pixels) -> list of road dicts in metres:
       dict(name, geoms=[dict(x, y, hdg, length, curv)], lanes=[(width, type, mark)], ...) lanes are right lanes -1..-n"""
    spec = SITES[site]
    s = scale_of(spec["ref_log"])
    roads = []
    for e in spec["elements"]:
        if e["kind"] == "carriageway":
            a, b = _m(e["p0"], s), _m(e["p1"], s)
            d = b - a
            widths = [w * s for w in e["lanes_px"]] if "lanes_px" in e else \
                [e["width_px"] * s / max(1, round(e["width_px"] * s / 3.5))] * max(1, round(e["width_px"] * s / 3.5))
            n = len(widths)
            lanes = [(w, "driving", "broken" if i < n - 1 else "solid") for i, w in enumerate(widths)]
            roads.append(dict(name=e["name"], geoms=[dict(x=a[0], y=a[1], hdg=np.arctan2(d[1], d[0]),
                                                          length=float(np.hypot(*d)), curv=0.0)],
                              lanes=lanes, center_mark="solid"))
        elif e["kind"] == "ring":
            c, R = _m(e["center"], s), e["r_px"] * s
            th0 = -np.pi / 2                              # start at the south point of the island, run CCW
            x0, y0 = c[0] + R * np.cos(th0), c[1] + R * np.sin(th0)
            n = len(e["lanes_m"])
            lanes = [(w, "driving", "broken" if i < n - 1 else "solid") for i, w in enumerate(e["lanes_m"])]
            # CCW circle: centre on the LEFT, so right lanes (negative ids) lie outside the island. Curvature +1/R.
            # Lanes to the right of a curve of radius R: fine as long as R > 0 on the left side.
            roads.append(dict(name=e["name"], geoms=[dict(x=x0, y=y0, hdg=th0 + np.pi / 2, length=2 * np.pi * R, curv=1.0 / R)],
                              lanes=lanes, center_mark="solid"))
        elif e["kind"] == "rect":
            (u0, u1), (v0, v1) = e["u"], e["v"]
            # long axis as reference line, through the middle; one lane each side
            if (u1 - u0) >= (v1 - v0):
                a, b, w = _m((u0, (v0 + v1) / 2), s), _m((u1, (v0 + v1) / 2), s), (v1 - v0) * s
            else:
                a, b, w = _m(((u0 + u1) / 2, v0), s), _m(((u0 + u1) / 2, v1), s), (u1 - u0) * s
            d = b - a
            roads.append(dict(name=e["name"], geoms=[dict(x=a[0], y=a[1], hdg=np.arctan2(d[1], d[0]), length=float(np.hypot(*d)), curv=0.0)],
                              lanes=[(w / 2, e["type"], "none")], left=[(w / 2, e["type"], "none")], center_mark="none"))
    return roads


def write_site_xodr(site, path, origin=(0.0, 0.0)):
    roads = build_roads(site)
    ox, oy = origin
    root = ET.Element("OpenDRIVE")
    ET.SubElement(root, "header", revMajor="1", revMinor="4", name=f"uit_{site}", version="1.0",
                  date=datetime.date.today().isoformat())
    for rid, r in enumerate(roads, 1):
        L = sum(g["length"] for g in r["geoms"])
        road = ET.SubElement(root, "road", name=r["name"], length=f"{L:.4f}", id=str(rid), junction="-1")
        ET.SubElement(road, "link")
        ET.SubElement(road, "type", s="0", type="town")
        pv = ET.SubElement(road, "planView")
        s0 = 0.0
        for g in r["geoms"]:
            ge = ET.SubElement(pv, "geometry", s=f"{s0:.4f}", x=f"{g['x'] - ox:.4f}", y=f"{g['y'] - oy:.4f}",
                               hdg=f"{g['hdg']:.6f}", length=f"{g['length']:.4f}")
            if g["curv"]:
                ET.SubElement(ge, "arc", curvature=f"{g['curv']:.8f}")
            else:
                ET.SubElement(ge, "line")
            s0 += g["length"]
        sec = ET.SubElement(ET.SubElement(road, "lanes"), "laneSection", s="0")
        if r.get("left"):
            left = ET.SubElement(sec, "left")
            for i, (w, typ, mark) in reversed(list(enumerate(r["left"], 1))):
                _lane(left, i, w, typ, mark)
        cen = ET.SubElement(ET.SubElement(sec, "center"), "lane", id="0", type="none", level="false")
        ET.SubElement(cen, "roadMark", sOffset="0", type=r["center_mark"], weight="standard", color="white", width="0.15")
        right = ET.SubElement(sec, "right")
        for i, (w, typ, mark) in enumerate(r["lanes"], 1):
            _lane(right, -i, w, typ, mark)
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    return len(roads)


def _lane(parent, lid, w, typ, mark):
    ln = ET.SubElement(parent, "lane", id=str(lid), type=typ, level="false")
    ET.SubElement(ln, "link")
    ET.SubElement(ln, "width", sOffset="0", a=f"{w:.3f}", b="0", c="0", d="0")
    ET.SubElement(ln, "roadMark", sOffset="0", type=mark, weight="standard", color="white", width="0.12")


if __name__ == "__main__":
    import sys
    site = sys.argv[1] if len(sys.argv) > 1 else "DJI_0141"
    out = PREP / f"{site}_map.xodr"
    print(write_site_xodr(site, out), "roads ->", out)
