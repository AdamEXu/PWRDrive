"""Monocular relative-depth inference (Depth Anything V2 small, ONNX).

Research-only: this runs the depth network on a single RGB frame and returns its raw
*relative inverse depth* (disparity-like, higher = closer, arbitrary affine scale). It
does NOT metric-align — that is align.py's job, fed by anchors.py. The output honors the
depth package's relative-prediction contract: float32 (H, W), resized back to the input
frame's resolution.

Model: ``onnx-community/depth-anything-v2-small`` (fp32 ``model.onnx``), downloaded by
Setup into ``assets/models/depth/``. The graph takes ``pixel_values`` (1, 3, H, W) with
H, W multiples of 14 and emits ``predicted_depth`` (1, H, W) — the ImageNet-normalized
DPT preprocessing below is the standard Depth Anything V2 recipe.

Provider preference is CoreML (Apple Neural Engine / GPU) then CPU; ORT silently
partitions unsupported nodes onto CPU, which is expected and not an error. The provider
that actually loaded is recorded in ``.active_provider``.
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

# Repo-relative default weights (Setup downloaded model.onnx + model_fp16.onnx here).
_ASSETS_MODELS_DEPTH = (
    Path(__file__).resolve().parents[3] / "assets" / "models" / "depth"
)
DEFAULT_MODEL_PATH = _ASSETS_MODELS_DEPTH / "model.onnx"

# ImageNet normalization (DPT / Depth Anything V2 preprocessing).
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Provider preference: Apple accelerator first, CPU as the guaranteed fallback.
_PREFERRED_PROVIDERS = ["CoreMLExecutionProvider", "CPUExecutionProvider"]

_DOWNLOAD_HINT = (
    "Depth model weights not found at {path}. Download them with:\n"
    "  uv run python -c \"from huggingface_hub import hf_hub_download; "
    "hf_hub_download('onnx-community/depth-anything-v2-small', 'onnx/model.onnx', "
    "local_dir='assets/models/depth')\"\n"
    "(Setup normally does this; see the depth package README.)"
)


class DepthEstimator:
    """Runs Depth Anything V2 small on RGB frames, returning relative inverse depth.

    ``predict(rgb)`` handles the full round trip: resize to ``input_hw`` (INTER_CUBIC),
    ImageNet-normalize to NCHW, run the session, then resize the prediction back to the
    source HxW (INTER_CUBIC). Only the ``session.run`` call is timed into
    ``.last_latency_ms``; ``.active_provider`` is the provider ORT actually placed the
    session on.
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        input_hw: tuple[int, int] = (392, 518),
        providers: list[str] | None = None,
    ):
        h, w = input_hw
        # DPT patch embedding is stride-14; non-multiples silently change the output
        # grid and break the resize-back contract, so reject them loudly.
        if h % 14 != 0 or w % 14 != 0:
            raise ValueError(
                f"input_hw={input_hw} must be multiples of 14 (got H={h}, W={w})"
            )
        self.input_hw = (int(h), int(w))

        path = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
        if not path.is_file():
            raise FileNotFoundError(_DOWNLOAD_HINT.format(path=path))
        self.model_path = path

        want = providers if providers is not None else _PREFERRED_PROVIDERS
        # Keep only providers this ORT build actually offers, preserving preference order.
        available = ort.get_available_providers()
        use = [p for p in want if p in available]
        if not use:
            use = ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(path), providers=use)
        # get_providers() returns the placement order; the first is the primary.
        self.active_provider = self.session.get_providers()[0]

        self._input_name = self.session.get_inputs()[0].name
        self.last_latency_ms: float | None = None

    def _preprocess(self, rgb: np.ndarray) -> np.ndarray:
        h_in, w_in = self.input_hw
        # cv2.resize takes dsize as (width, height).
        resized = cv2.resize(rgb, (w_in, h_in), interpolation=cv2.INTER_CUBIC)
        x = resized.astype(np.float32) / 255.0
        x = (x - _IMAGENET_MEAN) / _IMAGENET_STD
        x = np.transpose(x, (2, 0, 1))[None]  # NCHW
        return np.ascontiguousarray(x, dtype=np.float32)

    def predict(self, rgb: np.ndarray) -> np.ndarray:
        """Relative inverse depth (H, W) float32 for an RGB (H, W, 3) uint8 frame.

        Higher = closer (disparity-like); scale is arbitrary. Output is resized back to
        the input frame's resolution so it lines up pixel-for-pixel with ``rgb``.
        """
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"rgb must be (H, W, 3); got {rgb.shape}")
        src_h, src_w = rgb.shape[:2]

        x = self._preprocess(rgb)
        t0 = time.perf_counter()
        out = self.session.run(None, {self._input_name: x})[0]
        self.last_latency_ms = (time.perf_counter() - t0) * 1000.0

        pred = np.asarray(out).squeeze()  # (h_in, w_in)
        pred = cv2.resize(
            pred.astype(np.float32), (src_w, src_h), interpolation=cv2.INTER_CUBIC
        )
        return np.ascontiguousarray(pred, dtype=np.float32)


def _colorize(inv_depth: np.ndarray) -> np.ndarray:
    """Normalize inverse depth to a TURBO colormap BGR image (for eyeballing only)."""
    finite = np.isfinite(inv_depth)
    lo, hi = np.percentile(inv_depth[finite], [2, 98]) if finite.any() else (0.0, 1.0)
    norm = np.clip((inv_depth - lo) / max(hi - lo, 1e-9), 0, 1)
    return cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)


def _main() -> None:
    import sys

    if len(sys.argv) != 2:
        print("usage: uv run python -m pwrdrive.perception.depth.model <image.png>")
        raise SystemExit(2)

    in_path = Path(sys.argv[1])
    bgr = cv2.imread(str(in_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise SystemExit(f"could not read image: {in_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    est = DepthEstimator()
    inv = est.predict(rgb)
    print(f"provider={est.active_provider}  latency={est.last_latency_ms:.1f} ms")
    print(f"inv-depth: shape={inv.shape} min={inv.min():.4f} max={inv.max():.4f}")

    out_path = in_path.with_name(in_path.stem + "_depth.png")
    cv2.imwrite(str(out_path), _colorize(inv))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    _main()
