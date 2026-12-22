"""Checks of the calibration input and sidecar checks of export_rubik.py. Run with the export venv: <export venv>/bin/python test_export.py"""

import subprocess
import sys
import tempfile
from pathlib import Path

import calibration
import cv2
import export_rubik
import numpy as np


def raises(make):
    try:
        list(make())
    except SystemExit:
        return True
    return False


def test_an_undecodable_calibration_image_stops_the_export():
    with tempfile.TemporaryDirectory() as folder:
        good, bad = Path(folder) / "good.jpg", Path(folder) / "bad.jpg"
        cv2.imwrite(str(good), np.zeros((360, 640, 3), np.uint8))
        bad.write_bytes(b"not a jpeg")
        assert len(list(export_rubik.calibration_batches([good]))) == 1
        assert raises(lambda: export_rubik.calibration_batches([good, bad]))


def test_a_changed_image_fails_its_manifest():
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        (root / "images").mkdir()
        cv2.imwrite(str(root / "images/a.jpg"), np.zeros((8, 8, 3), np.uint8))
        manifest = root / "m.txt"
        manifest.write_text(f"# test\nimages/a.jpg {calibration.digest(root / 'images/a.jpg')}\n")
        assert calibration.read(manifest, root) == [root / "images/a.jpg"]
        cv2.imwrite(str(root / "images/a.jpg"), np.full((8, 8, 3), 9, np.uint8))
        assert raises(lambda: calibration.read(manifest, root))


def test_int8_export_requires_a_manifest():
    proc = subprocess.run(
        [sys.executable, str(export_rubik.HERE / "export_rubik.py"), "weights.pt", "out.tflite"],
        capture_output=True, text=True,
    )
    assert proc.returncode != 0
    assert "--manifest is required" in proc.stderr


def test_tool_versions_reports_export_stack():
    versions = export_rubik.tool_versions()
    for key in ("python", "torch", "ultralytics", "tensorflow", "onnx", "onnx2tf", "ai_edge_litert"):
        assert versions.get(key), f"missing tool version for {key}"


def test_relative_data_path_survives_chdir():
    import os

    prev = os.getcwd()
    with tempfile.TemporaryDirectory() as folder:
        base = Path(folder)
        data = base / "rel_data"
        (data / "images").mkdir(parents=True)
        img = data / "images" / "a.jpg"
        cv2.imwrite(str(img), np.zeros((360, 640, 3), np.uint8))
        manifest = base / "m.txt"
        manifest.write_text(f"# test\nimages/a.jpg {calibration.digest(img)}\n")
        work = base / "work"
        work.mkdir()
        try:
            os.chdir(base)
            _, _, paths = export_rubik.load_calibration(Path("m.txt"), Path("rel_data"))
            assert all(p.is_absolute() for p in paths)
            os.chdir(work)
            assert len(list(export_rubik.calibration_batches(paths))) == 1
        finally:
            os.chdir(prev)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
