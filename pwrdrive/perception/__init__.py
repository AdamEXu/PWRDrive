"""Perception-in-the-loop, sim side (perception_plan.md §2/§5, Waves C+E).

The sim is the robot's BODY: this package renders the four real OV2311 cameras of
``robot0`` at the REAL intrinsics + lens distortion and hands the frames to the infra
feeder transport, which streams them (MJPEG, 800x600) into the emulated Pis where the
team's UNMODIFIED ``april-server`` consumes them. See ``frame_export.py`` for the
service and the ``FrameSink`` handoff contract, ``bridge.py`` for the TCP transport to
the in-VM receivers, ``orchestrator.py`` for the full-loop ``PerceptionStack``
(``pwrdrive run --perception``), ``proto/`` for the team's real generated protobuf
bindings, and ``calibration.py`` for the cited camera calibration data.
"""

from __future__ import annotations

from importlib import import_module

from pwrdrive.perception.calibration import CAMERA_CALIB, CameraCalibration

# Lazy for two reasons. bridge and frame_export import cv2, whose bundled SDL2 clashes with
# pygame's on macOS, and `run --dash` needs only calibration and robot_detect from here.
# orchestrator would be a cycle (autobahn_bridge -> pwrdrive.perception.proto -> here ->
# orchestrator -> autobahn_bridge).
_LAZY = {
    "DEFAULT_CAMERA_ENDPOINTS": "bridge",
    "FeederSink": "bridge",
    "CallbackSink": "frame_export",
    "FrameExport": "frame_export",
    "FrameExportConfig": "frame_export",
    "FrameSink": "frame_export",
    "LocalDirSink": "frame_export",
    "TagVisibility": "frame_export",
    "PerceptionStack": "orchestrator",
    "PerceptionStackConfig": "orchestrator",
    "run_perception_headless": "orchestrator",
}


def __getattr__(name: str):
    if name in _LAZY:
        return getattr(import_module(f"{__name__}.{_LAZY[name]}"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CAMERA_CALIB",
    "DEFAULT_CAMERA_ENDPOINTS",
    "CameraCalibration",
    "CallbackSink",
    "FeederSink",
    "FrameExport",
    "FrameExportConfig",
    "FrameSink",
    "LocalDirSink",
    "PerceptionStack",
    "PerceptionStackConfig",
    "TagVisibility",
    "run_perception_headless",
]
