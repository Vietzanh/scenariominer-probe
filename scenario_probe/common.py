"""Canonical schema, per-type constants and small math helpers shared by loaders / QA / detectors."""
import numpy as np

DT = 0.1  # all three datasets are (resampled to) 10 Hz

# canonical actor types
MOTOR = {"car", "truck", "bus", "motorcycle", "tricycle"}      # motor vehicles: subjects / cutters
TWO_WHEEL = {"motorcycle", "bicycle"}
PED = "pedestrian"
NON_AGENT = {"static", "unknown"}                                 # kept in the scene, never used by detectors

# default footprint [length, width] (m) when the dataset has none or the value is implausible
DEFAULT_DIMS = {
    "car": (4.6, 1.9), "truck": (7.5, 2.4), "bus": (11.0, 2.6), "motorcycle": (2.0, 0.8),
    "bicycle": (1.8, 0.6), "tricycle": (2.8, 1.2), "pedestrian": (0.6, 0.6),
    "static": (1.0, 1.0), "unknown": (1.0, 1.0),
}
# plausible ranges (L_min, L_max, W_min, W_max)
DIM_RANGE = {
    "car": (2.5, 7.0, 1.3, 2.6), "truck": (4.0, 20.0, 1.6, 3.2), "bus": (6.0, 20.0, 2.0, 3.2),
    "motorcycle": (1.2, 3.0, 0.4, 1.4), "bicycle": (1.0, 2.5, 0.3, 1.2), "tricycle": (1.5, 4.5, 0.8, 2.0),
    "pedestrian": (0.2, 1.5, 0.2, 1.5),
}
# kinematic plausibility limits: max speed (m/s), max |longitudinal acc| (m/s^2) after smoothing
V_MAX = {"car": 45, "truck": 35, "bus": 30, "motorcycle": 35, "bicycle": 15, "tricycle": 20, "pedestrian": 4.5,
         "static": 45, "unknown": 45}
A_MAX = {"pedestrian": 5.0}
A_MAX_DEFAULT = 10.0
YAW_RATE_MAX = 2.5  # rad/s for vehicles moving > 3 m/s


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def to_frame(px, py, ox, oy, oyaw):
    """Express point(s) (px,py) in the body frame of (ox,oy,oyaw): returns (lon, lat)."""
    dx, dy = px - ox, py - oy
    c, s = np.cos(oyaw), np.sin(oyaw)
    return dx * c + dy * s, -dx * s + dy * c
