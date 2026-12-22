"""Standalone metric-depth-calibration research code (NOT wired into PerceptionStack).

This package is an offline experiment kit, not part of the perception-in-the-loop runtime.
It studies whether a monocular relative-depth network (Depth Anything V2 small, ONNX) can
be turned into usable *metric* depth on the sim's pinhole camera frames by anchoring its
affine-ambiguous output to a few metric points (AprilTag corners, or idealized ground-truth
samples). Nothing here touches ``PerceptionStack``, the orchestrator, autobahn, or the Pis
— it only reads sim state and renders, exactly like the display feeds.

Layout:
  * ``align`` / ``metrics`` / ``gating`` — pure-numpy math core (scale/shift fit, error
    metrics, per-frame accept/reject gate). Import-light: no cv2/mujoco/onnx.
  * ``anchors`` — sparse metric anchors from ground truth or AprilTags (cv2 + pyapriltags).
  * ``model`` — the ONNX relative-depth estimator (onnxruntime).
  * ``truth`` / ``harness`` — ground-truth RGB-D rendering + the static-scene capture
    fixture (mujoco).
  * ``pipeline`` — the canonical single-frame path (`run_frame`) every experiment calls.

Heavy dependencies are imported LAZILY (PEP 562 ``__getattr__``): pulling in the numpy-only
API — e.g. ``from pwrdrive.perception.depth import fit_scale_shift`` — does not load
onnxruntime or mujoco. Those arrive only when a name that needs them is first accessed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

# Numpy-only core: safe to import eagerly (no cv2/mujoco/onnx pulled in).
from pwrdrive.perception.depth.align import (
    AlignResult,
    fit_scale_shift,
    metric_from_relative,
)
from pwrdrive.perception.depth.gating import GateVerdict, gate_frame
from pwrdrive.perception.depth.metrics import depth_metrics, oracle_scale_shift

if TYPE_CHECKING:  # for type-checkers only; no runtime heavy import
    from pwrdrive.perception.depth.anchors import (
        DEFAULT_TAG_SIZE_M,
        Anchor,
        anchors_from_apriltags,
        anchors_from_truth,
        anchors_to_arrays,
    )
    from pwrdrive.perception.depth.geometry_anchors import FieldGeometryAnchorSource
    from pwrdrive.perception.depth.harness import (
        FrameRecord,
        StaticScene,
        load_frames,
        save_frames,
    )
    from pwrdrive.perception.depth.model import DEFAULT_MODEL_PATH, DepthEstimator
    from pwrdrive.perception.depth.pipeline import FrameResult, run_frame
    from pwrdrive.perception.depth.truth import TruthRenderer

# name -> submodule that defines it; resolved lazily on first access.
_LAZY: dict[str, str] = {
    # anchors (cv2 + pyapriltags)
    "Anchor": "anchors",
    "anchors_from_truth": "anchors",
    "anchors_from_apriltags": "anchors",
    "anchors_to_arrays": "anchors",
    "DEFAULT_TAG_SIZE_M": "anchors",
    # model (onnxruntime)
    "DepthEstimator": "model",
    "DEFAULT_MODEL_PATH": "model",
    # truth + harness + geometry anchoring (mujoco)
    "TruthRenderer": "truth",
    "FieldGeometryAnchorSource": "geometry_anchors",
    "StaticScene": "harness",
    "FrameRecord": "harness",
    "save_frames": "harness",
    "load_frames": "harness",
    # pipeline (pulls model/anchors lazily itself)
    "run_frame": "pipeline",
    "FrameResult": "pipeline",
}


def __getattr__(name: str):  # PEP 562: lazy attribute resolution
    mod_name = _LAZY.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    mod = importlib.import_module(f"{__name__}.{mod_name}")
    return getattr(mod, name)


def __dir__() -> list[str]:
    return sorted([*globals().keys(), *_LAZY.keys()])


__all__ = [
    "AlignResult",
    "fit_scale_shift",
    "metric_from_relative",
    "GateVerdict",
    "gate_frame",
    "depth_metrics",
    "oracle_scale_shift",
    "Anchor",
    "anchors_from_truth",
    "anchors_from_apriltags",
    "anchors_to_arrays",
    "DEFAULT_TAG_SIZE_M",
    "DepthEstimator",
    "DEFAULT_MODEL_PATH",
    "TruthRenderer",
    "FieldGeometryAnchorSource",
    "StaticScene",
    "FrameRecord",
    "save_frames",
    "load_frames",
    "run_frame",
    "FrameResult",
]
