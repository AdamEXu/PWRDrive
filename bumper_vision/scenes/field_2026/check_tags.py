"""Read the tag photographs from check_scene.py: right id, upright, and centred on the WPILib pose."""

import sys
from pathlib import Path

import cv2
import numpy as np

VIEW_METRES, SIDE_METRES = 0.30, 0.1651


def main():
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), params)
    offsets, sides = [], []
    paths = sorted(Path(sys.argv[1]).glob("*.png"))
    assert len(paths) == 32, f"{len(paths)} photographs"
    for path in paths:
        image = cv2.imread(str(path), 0)
        corners, ids, _ = detector.detectMarkers(image)
        assert ids is not None and ids.ravel().tolist() == [int(path.stem)], (path.name, ids)
        c = corners[0][0]
        metres = VIEW_METRES / image.shape[1]
        offsets.append(np.linalg.norm(c.mean(0) - (image.shape[1] / 2 - 0.5)) * metres)
        sides.append(np.linalg.norm(np.roll(c, -1, 0) - c, axis=1).mean() * metres)
        edge = c[1] - c[0]
        turned = abs(np.degrees(np.arctan2(edge[1], edge[0]))) % 180
        assert min(turned, 180 - turned) < 2, (path.name, turned)
    print(f"{len(paths)} tags read. Centre error: largest {max(offsets) * 1000:.1f} mm. Side {np.mean(sides) * 1000:.1f} mm, expected {SIDE_METRES * 1000:.1f} mm")
    assert max(offsets) < 0.005 and abs(np.mean(sides) - SIDE_METRES) < 0.003


main()
