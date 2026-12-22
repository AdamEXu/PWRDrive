"""Unit tests for bumper_vision S6b: ignore.json handling, calibration manifests, predict_tflite clipping, and queue.sh regex."""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")
import cv2  # noqa: E402

TRAIN_DIR = Path(__file__).resolve().parents[1] / "bumper_vision" / "train"


@pytest.fixture(autouse=True)
def on_train_path(monkeypatch):
    before = set(sys.modules)
    monkeypatch.syspath_prepend(str(TRAIN_DIR))
    yield
    for name in set(sys.modules) - before:
        if str(TRAIN_DIR) in str(getattr(sys.modules[name], "__file__", "")):
            del sys.modules[name]


def test_ignore_regions_do_not_penalize_same_class_only():
    import score

    frame = {
        "cls": np.array([0], int),
        "box": np.array([[10.0, 10.0, 50.0, 50.0]]),
        # Ignore region for class 0 (red) at [100, 100, 140, 140]
        "ignore": np.array([[0.0, 100.0, 100.0, 140.0, 140.0]]),
    }
    dets = [
        [0, 0.9, 10.0, 10.0, 50.0, 50.0],    # TP class 0
        [0, 0.8, 102.0, 102.0, 138.0, 138.0],  # Inside class-0 ignore -> -1 (ignored)
        [0, 0.7, 200.0, 200.0, 240.0, 240.0],  # Outside ignore -> 0 (FP)
        [1, 0.85, 102.0, 102.0, 138.0, 138.0],  # Class-1 det inside class-0 ignore -> 0 (FP)
    ]
    _, out0, _, total0 = score.match(dets, frame, cls=0, iou=0.5)
    assert total0 == 1
    assert out0.tolist() == [1, -1, 0]

    _, out1, _, total1 = score.match(dets, frame, cls=1, iou=0.5)
    assert total1 == 0
    assert out1.tolist() == [0]


def test_prepare_write_regions_scales_to_resized_pixels(tmp_path):
    import prepare

    src = tmp_path / "src"
    out = tmp_path / "out"
    (src / "images" / "train").mkdir(parents=True)
    (out / "images" / "train").mkdir(parents=True)
    cv2.imwrite(str(src / "images" / "train" / "f.jpg"), np.zeros((720, 1280, 3), np.uint8))
    cv2.imwrite(str(out / "images" / "train" / "f.jpg"), np.zeros((360, 640, 3), np.uint8))
    (src / "ignore.json").write_text(json.dumps({"f.jpg": [[1, 100, 200, 300, 400]]}))

    count = prepare.write_regions([src], out)
    assert count == 1
    merged = json.loads((out / "ignore.json").read_text())
    assert merged == {"f.jpg": [[1, 50.0, 100.0, 150.0, 200.0]]}


def test_calibration_pick_is_arm_matched_and_digest_verified(tmp_path):
    import calibration

    imgs = tmp_path / "images" / "train"
    imgs.mkdir(parents=True)
    names = ["real_0.jpg", "real_1.jpg", "real_2.jpg", "synth_0.jpg", "synth_1.jpg", "synth_r3_extra.jpg"]
    for idx, name in enumerate(names):
        cv2.imwrite(str(imgs / name), np.full((16, 16, 3), idx * 30, np.uint8))

    # Arm list excludes synth_r3_extra.jpg
    arm = tmp_path / "r2all_s0.txt"
    arm.write_text("\n".join(f"./images/train/{n}" for n in names[:-1]) + "\n")

    picked = calibration.pick(tmp_path, "r2all_s0.txt", real=2, synthetic=2)
    assert len(picked) == 4
    assert "images/train/synth_r3_extra.jpg" not in picked
    assert sum(Path(p).name.startswith("synth_") for p in picked) == 2

    manifest = tmp_path / "manifest.txt"
    manifest.write_text("# arm-matched\n" + "".join(f"{p} {calibration.digest(tmp_path / p)}\n" for p in picked))
    assert calibration.read(manifest, tmp_path) == [tmp_path / p for p in picked]

    # Over-requesting fails loudly
    with pytest.raises(SystemExit):
        calibration.pick(tmp_path, "r2all_s0.txt", real=5, synthetic=0)

    # Tampering with a file fails manifest verification
    cv2.imwrite(str(imgs / "real_0.jpg"), np.full((16, 16, 3), 255, np.uint8))
    with pytest.raises(SystemExit):
        calibration.read(manifest, tmp_path)


def test_predict_tflite_clips_boxes_to_image_bounds_and_handles_empty():
    import predict_tflite

    # 640x360 image letterboxed into 640x640 -> scale=1.0, left=0, top=140
    img = np.zeros((360, 640, 3), np.uint8)
    square, scale, left, top = predict_tflite.letterbox(img)
    assert (square.shape, scale, left, top) == ((640, 640, 3), 1.0, 0, 140)

    # Box 0 extends above top bar (y1=100 < 140) and below bottom bar (y2=550 > 500)
    # Box 1 lies entirely inside top letterbox bar (y in [10, 120]) -> clipped to y=[0, 0], dropped
    # Box 2 is below confidence threshold
    boxes = np.array([
        [10.0, 100.0, 200.0, 550.0],
        [10.0, 10.0, 100.0, 120.0],
        [50.0, 200.0, 120.0, 260.0],
    ])
    scores = np.array([0.8, 0.9, 0.0005])
    classes = np.array([1, 0, 0])

    out = predict_tflite.decode_detections(boxes, scores, classes, img.shape, scale, left, top)
    assert len(out) == 1
    cls_id, conf, x1, y1, x2, y2 = out[0]
    assert cls_id == 1
    assert conf == pytest.approx(0.8)
    assert (x1, y1, x2, y2) == (10.0, 0.0, 200.0, 360.0)

    # Empty detections return [] without crashing NMS
    empty = predict_tflite.decode_detections(np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,)), img.shape, scale, left, top)
    assert empty == []


def test_predict_tflite_preserves_non_640_image_pixels_and_as_bytes():
    import predict_tflite

    # 960x600 camera image -> scale = 640/960 = 2/3, resized 640x400, top=120, left=0
    img = np.zeros((600, 960, 3), np.uint8)
    _, scale, left, top = predict_tflite.letterbox(img)
    assert (scale, left, top) == (pytest.approx(640 / 960), 0, 120)

    # In 640 square: [64, 184, 128, 248] -> in 960x600 image: [96, 96, 192, 192]
    boxes = np.array([[64.0, 184.0, 128.0, 248.0]])
    scores = np.array([0.9])
    classes = np.array([1])
    out = predict_tflite.decode_detections(boxes, scores, classes, img.shape, scale, left, top)
    assert out == [[1, 0.9, 96.0, 96.0, 192.0, 192.0]]

    # --as-bytes rounds score to 1/256 step and box corners to 640/255 step before pixel rounding
    out_bytes = predict_tflite.decode_detections(
        np.array([[100.0, 200.0, 200.0, 300.0]]), np.array([0.501]), np.array([0]),
        (640, 640, 3), 1.0, 0, 0, as_bytes=("boxes", "scores"),
    )
    assert out_bytes[0][1] == round(round(0.501 * 256) / 256, 5)


def test_queue_sh_driving_pattern_matches_trainers_only():
    text = (TRAIN_DIR / "queue.sh").read_text()
    vars_ = {}
    for line in text.splitlines():
        m = re.match(r"^(_name|_job|_python|_uv|DRIVING)=(['\"])(.*)\2$", line.strip())
        if m:
            val = m.group(3)
            for k, v in vars_.items():
                val = val.replace(f"${k}", v)
            val = val.replace(r"\$", "$").replace("\\\\", "\\")
            vars_[m.group(1)] = val
    pattern = re.compile(vars_["DRIVING"])

    positives = [
        "python -m pwrdrive.learned_driving.train_v6 --seed 0",
        "/usr/bin/python3.12 -u -m pwrdrive.learned_driving.train_v5",
        "uv run python -m pwrdrive.learned_driving.train_2026 --epochs 10",
        "uv run --project . python scripts/learned_driving/human_train.py",
        "uv run -m pwrdrive.learned_driving.defense_train --seed 1",
        "/Users/adam/repo/.venv/bin/python /Users/adam/repo/pwrdrive/learned_driving/arena_train.py",
    ]
    negatives = [
        "train/.venv/bin/python train/train.py r23all --seed 0",
        "python -m pwrdrive.learned_driving.eval_v6 --checkpoint runs/learned_driving/train_v6/best.npz",
        "less runs/learned_driving/train_v6/log.txt",
        "uv run pytest tests/test_learned_v6.py",
        "python -m pwrdrive.learned_driving.v6_video",
    ]
    for cmd in positives:
        assert pattern.search(cmd), f"queue.sh DRIVING pattern missed trainer: {cmd}"
    for cmd in negatives:
        assert not pattern.search(cmd), f"queue.sh DRIVING pattern falsely matched: {cmd}"


def test_committed_candidate_sidecars_are_complete_and_hash_consistent():
    import hashlib

    candidates = sorted((TRAIN_DIR / "candidates").glob("*.tflite.meta.json"))
    assert len(candidates) >= 2
    required = {
        "model", "model_sha256", "weights_sha256", "arm", "seed", "masked",
        "quantization_mode", "size_bytes", "input_size", "steps", "float_steps", "int8_steps",
        "op_counts_by_dtype", "op_breakdown", "inputs", "outputs", "tool_versions", "eval",
    }
    for path in candidates:
        raw = path.read_text()
        meta = json.loads(raw, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"non-JSON constant {c}")))
        missing = required - set(meta)
        assert not missing, f"{path.name} missing fields: {missing}"
        assert meta["input_size"] == 640
        assert len(meta["inputs"]) == 1 and len(meta["outputs"]) == 3
        assert "val_masked" in meta["eval"] and "mAP50_ci95" in meta["eval"]["val_masked"]
        if meta["quantization_mode"].startswith("int8"):
            manifest_path = TRAIN_DIR / "calibration" / meta["manifest"]
            assert manifest_path.exists(), f"missing manifest {manifest_path}"
            digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
            assert meta["manifest_sha256"] == digest

