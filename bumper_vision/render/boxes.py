"""Turn a robot-id map into boxes under the pilot's label convention."""

import cv2
import numpy as np

# As in robots/labels.py, which needs Blender.
COVERS = {"field": 240, "fuel": 241, "person": 242, "own": 243, "clutter": 244}
ROBOT_BODY = 200
CLASSES = ("red_bumper", "blue_bumper")
# In pixels of a frame 640 wide. Real labels go down to about 3 px high and 10 px wide (5th percentile 4 x 10).
MIN_WIDTH, MIN_HEIGHT, MIN_AREA = 7.0, 3.0, 20.0
# Small patches need a clear colour; on large ones a person can read a dim or navy bumper.
# The very large ones only need light, since white digits and warm lamps can cancel their colour.
MIN_COLOUR_SMALL, MIN_COLOUR_LARGE, LARGE_AREA, MIN_LIGHT = 20.0, 5.0, 400.0, 28.0
# A patch smaller than PATCH_AREA must also show this share of the bumper side facing the camera.
MIN_SHARE, PATCH_AREA = 0.08, 150.0
# Such a patch must also fill this much of its box: far slivers on either side of a pole show nothing in between.
MIN_FILL = 0.22
# At any size, scattered slivers make a box around mostly other things: the largest part spans little of the box, the
# pixels fill little of it, and that part is too small to recognise alone.
MAX_PART, SCATTER_FILL, MIN_PART = 0.30, 0.25, 100.0
# A small patch broken up by wires, branches or another robot must also stand out from what is around it.
BROKEN_FILL, MIN_CONTRAST = 0.5, 42.0
# Up to FAINT_AREA, low colour contrast is fine for a dark bumper or a readable number, but not for a patch that also
# has the Lab colour of its surroundings and no detail inside: motion blur, haze or a reflection has erased it.
FAINT_AREA = 3000.0
MIN_DIFFERENCE, MIN_DETAIL = 13.0, 13.0
# Slivers thinner than this do not stretch a box, unless they make up a good part of the bumper.
SLIVER, SOLID_SHARE = 1.6, 0.8
SIDE_METRES = 0.85 * 0.13


def _parts(mask, per_px):
    """Number the separate parts of a mask. Parts closer than about 4 px count as one, since wires, branches and
    bars cut a visible bumper into strips."""
    size = max(3, int(round(4 * per_px)) | 1)
    return cv2.connectedComponents(cv2.dilate(mask.astype(np.uint8), np.ones((size, size), np.uint8)), connectivity=8)[1]


def _visible(mask, per_px):
    """Drop specks seen through gaps in a robot: they would stretch the box without helping a person."""
    parts = _parts(mask, per_px)
    if parts.max() < 2:
        return mask
    areas = np.bincount(parts[mask], minlength=parts.max() + 1) / per_px**2
    keep = areas >= max(4.0, 0.015 * areas.sum())
    keep[0] = False
    return mask & keep[parts]


def _solid(mask, per_px):
    """Drop hairlines, such as a bumper seen through the crack between two crates."""
    size = max(2, round(SLIVER * per_px))
    border = 3 * size
    padded = np.pad(mask.astype(np.uint8), border, mode="edge")
    solid = cv2.morphologyEx(padded, cv2.MORPH_OPEN, np.ones((size, size), np.uint8))[border:-border, border:-border]
    if solid.sum() < SOLID_SHARE * mask.sum():
        return mask
    return mask & (cv2.dilate(solid, np.ones((2 * size + 1, 2 * size + 1), np.uint8)) > 0)


def _scattered(mask, box, fill, per_px):
    x0, y0, x1, y1 = box
    if fill >= SCATTER_FILL:
        return False
    parts = _parts(mask, per_px)
    areas = np.bincount(parts[mask])
    largest = areas.argmax()
    ys, xs = np.nonzero(mask & (parts == largest))
    span = (np.ptp(xs) + 1) * (np.ptp(ys) + 1) / ((x1 - x0) * (y1 - y0))
    return bool(span < MAX_PART and fill * areas[largest] / per_px**2 < MIN_PART)


def _colourful(image, mask, cls):
    """Lean of the pixels to the alliance colour (low for silhouettes and blown-out bumpers) and their brightness."""
    small = cv2.resize(mask.astype(np.float32), image.shape[1::-1], interpolation=cv2.INTER_AREA) > 0.6
    if not small.any():
        small = cv2.resize(mask.astype(np.float32), image.shape[1::-1], interpolation=cv2.INTER_AREA) > 0.25
    if not small.any():
        return 0.0, 0.0
    b, g, r = image[small].astype(float).T
    lean = r - np.maximum(g, b) if cls == 0 else b - r
    return float(np.percentile(lean, 60)), float(np.percentile(np.maximum(np.maximum(r, g), b), 60))


def _contrast(image, mask, cls):
    """How the bumper stands out from what is within about 4 px of 640: lead in alliance colour of its strongest pixels,
    Lab distance between the medians, and Lab spread inside the bumper."""
    cover = cv2.resize(mask.astype(np.float32), image.shape[1::-1], interpolation=cv2.INTER_AREA)
    ys, xs = np.nonzero(cover > 0.02)
    pad = max(3, round(4 * image.shape[1] / 640))
    window = np.s_[max(0, ys.min() - pad) : ys.max() + 1 + pad, max(0, xs.min() - pad) : xs.max() + 1 + pad]
    b, g, r = np.moveaxis(image[window].astype(float), 2, 0)
    lean = r - np.maximum(g, b) if cls == 0 else b - r
    lab = cv2.cvtColor(image[window].astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    cover = cover[window]
    inside = cover > min(0.5, cover.max() * 0.9)
    around = cv2.dilate((cover > 0.02).astype(np.uint8), np.ones((3, 3), np.uint8)) == 0
    lead = np.percentile(lean[inside], 85) - np.median(lean[around])
    difference = np.linalg.norm(np.median(lab[inside], 0) - np.median(lab[around], 0))
    return float(lead), float(difference), float(np.linalg.norm(lab[inside].std(0)))


def _extent(mask):
    ys, xs = np.nonzero(mask)
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def _problem(image, mask, cls, side, per_px):
    """Why a person could not label this bumper, or None. side is the area of a whole bumper side there, at 640 wide."""
    x0, y0, x1, y1 = _extent(mask)
    area = mask.sum() / per_px**2
    if (x1 - x0) / per_px < MIN_WIDTH or (y1 - y0) / per_px < MIN_HEIGHT or area < MIN_AREA:
        return "size"
    fill = mask.sum() / ((x1 - x0) * (y1 - y0))
    small = area < PATCH_AREA
    if small and (area / side < MIN_SHARE or fill < MIN_FILL) or _scattered(mask, (x0, y0, x1, y1), fill, per_px):
        return "hidden"
    colour, light = _colourful(image, mask, cls)
    if area >= LARGE_AREA and light < MIN_LIGHT:
        return "colour"
    if area >= FAINT_AREA:
        return None
    if area < LARGE_AREA and colour < (MIN_COLOUR_SMALL if small else MIN_COLOUR_LARGE):
        return "colour"
    lead, difference, detail = _contrast(image, mask, cls)
    broken = small and fill < BROKEN_FILL
    if lead < MIN_CONTRAST and (broken or difference < MIN_DIFFERENCE and detail < MIN_DETAIL):
        return "faint"
    return None


def hidden_by(ids, whole, robot):
    """Share of a bumper still visible, of what the robot alone would show inside the frame, and what hides the rest."""
    full = (whole >> (robot - 1) & 1).astype(bool)
    total = full.sum()
    in_front = np.bincount(ids[full & (ids != robot)], minlength=256) / max(total, 1)
    shares = {name: in_front[value] for name, value in COVERS.items()}
    shares["robot"] = in_front[:ROBOT_BODY].sum() - in_front[0] + in_front[ROBOT_BODY : min(COVERS.values())].sum()
    return float((full & (ids == robot)).sum() / max(total, 1)), {k: round(float(v), 3) for k, v in shares.items() if v > 0.01}


def find(ids, robots, image, focal_px640, whole=None):
    """Boxes and skipped bumpers in pixels of `image`. ids may be larger than image.

    focal_px640 is the focal length in pixels of a frame 640 wide.
    """
    height, width = image.shape[:2]
    to_image = width / ids.shape[1]
    per_px = ids.shape[1] / 640
    boxes, skipped = [], []
    for robot in robots:
        mask = ids == robot["id"]
        if not mask.any():
            continue
        cls = CLASSES.index(robot["label"])
        mask = _visible(mask, per_px)
        if not mask.any():
            continue
        solid = _solid(mask, per_px)
        entry = {
            "class": cls,
            "box": [float(v * to_image) for v in _extent(solid)],
            "visible_px640": round(mask.sum() / per_px**2, 1),
            "robot": robot["id"],
            "colour": round(_colourful(image, mask, cls)[0], 1),
        }
        if whole is not None:
            share, causes = hidden_by(ids, whole, robot["id"])
            entry |= {"visible_fraction": round(share, 3), "hidden_by": causes}
        side = SIDE_METRES * (focal_px640 / robot["distance"]) ** 2
        reason = _problem(image, solid, cls, side, per_px)
        if reason and reason != "size":
            reason = _problem(image, mask, cls, side, per_px)
        if reason:
            skipped.append({**entry, "reason": reason})
        else:
            boxes.append(entry)
    return boxes, skipped
