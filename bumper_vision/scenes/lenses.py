"""Lens models for the planned robot camera, an Arducam B0495 (AR0234, 5.76 x 3.60 mm). Plain Python.

Approximate: no such camera has been measured. See docs/camera_hardware.md for where the numbers come from.
A lens maps the angle from its axis to a radius on a sensor SENSOR_MM wide.
"""

import math

import numpy as np

SENSOR_MM = 36.0
SENSOR_WIDTH, EFL = 5.76, 3.56
ASPECT = 1920 / 1200
NAMES = ("b0495", "b0495_wide")


def stock(rng):
    """The module's own 3.56 mm lens. k1 runs from rectilinear to the barrel that matches the vendor's 85 degrees."""
    focal = EFL / SENSOR_WIDTH * SENSOR_MM * rng.uniform(0.985, 1.015)
    k1 = rng.uniform(-0.14, 0.01)
    return {"model": "opencv_k1", "focal_mm": float(focal), "k1": float(k1)}


def wide(rng):
    """A 120 degree M12 lens: r = f tan(c a) / c, between fisheye (c = 0.38) and mildly barrelled (c = 0.75)."""
    half = math.radians(rng.uniform(114, 126)) / 2
    c = rng.uniform(0.38, 0.75)
    return {"model": "tan", "focal_mm": float(SENSOR_MM / 2 * c / math.tan(c * half)), "c": float(c)}


def sample(rng, name):
    """The model, with the polynomial that Blender renders: the exact truth for the labels."""
    model = {"b0495": stock, "b0495_wide": wide}[name](rng)
    model["polynomial"], model["fit_error_px960"] = polynomial(model)
    return model


def radius(model, angle):
    angle = np.asarray(angle, float)
    if model["model"] == "opencv_k1":
        t = np.tan(angle)
        return model["focal_mm"] * t * (1 + model["k1"] * t**2)
    return model["focal_mm"] * np.tan(model["c"] * angle) / model["c"]


def angle_table(model):
    """Angles and radii out to a little past the corner of the frame."""
    corner = SENSOR_MM / 2 * math.hypot(1, 1 / ASPECT) * 1.03
    angles = np.linspace(0, 1.5, 6001)
    radii = radius(model, angles)
    end = int(np.argmax(radii > corner))
    return angles[: end + 1], radii[: end + 1]


def polynomial(model):
    """Coefficients of angle = p1 r + p2 r^2 + p3 r^3 + p4 r^4 (r in mm), and the worst error in pixels at 960 wide."""
    angles, radii = angle_table(model)
    even = np.linspace(0, radii[-1], 800)
    target = np.interp(even, radii, angles)
    scale = radii[-1]
    terms = np.stack([(even / scale) ** k for k in (1, 2, 3, 4)], 1)
    fit = np.linalg.lstsq(terms, target, rcond=None)[0]
    error = np.abs(radius(model, terms @ fit) - even).max() * 960 / SENSOR_MM
    return [float(p / scale**k) for k, p in enumerate(fit, 1)], float(error)


def horizontal_view(model):
    angles, radii = angle_table(model)
    return float(2 * math.degrees(np.interp(SENSOR_MM / 2, radii, angles)))


def project(camera, points):
    """Points in the camera's frame (x right, y up, -z ahead) to (u right, v up) from the image centre, in image widths."""
    points = np.atleast_2d(points)
    off = np.hypot(points[:, 0], points[:, 1])
    angle = np.arctan2(off, -points[:, 2])
    if camera["projection"] == "pinhole":
        r = np.where(angle < 1.5, camera["focal_mm"] * np.tan(np.minimum(angle, 1.5)), 1e6)
    else:
        # The stereographic view is rendered from the first terms of its series, see randomize.spherical_polynomial().
        f = camera["focal_mm"]
        terms = (1 / f, 0, -1 / (12 * f**3)) if camera["projection"] == "stereographic" else camera["distortion"]["polynomial"]
        radii = np.linspace(0, camera["sensor_mm"] / 2 * math.hypot(1, 3 / 4) * 1.03, 2000)
        angles = sum(p * radii**k for k, p in enumerate(terms, 1))
        r = np.interp(angle, angles, radii, right=1e6)
    return points[:, :2] / np.maximum(off, 1e-9)[:, None] * (r / camera["sensor_mm"])[:, None]
