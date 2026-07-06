"""Perception-in-the-loop, sim side (perception_plan.md §2, Wave C).

The sim is the robot's BODY: this package renders the four real OV2311 cameras of
``robot0`` at the REAL intrinsics + lens distortion and hands the frames to the infra
feeder, which streams them (MJPEG, 800x600) into the emulated Pis where the team's
UNMODIFIED ``april-server`` consumes them. See ``frame_export.py`` for the service and
the ``FrameSink`` handoff contract, and ``calibration.py`` for the cited camera
calibration data.
"""

from __future__ import annotations

from pwrdrive.perception.calibration import CAMERA_CALIB, CameraCalibration
from pwrdrive.perception.frame_export import (
    CallbackSink,
    FrameExport,
    FrameExportConfig,
    FrameSink,
    LocalDirSink,
)

__all__ = [
    "CAMERA_CALIB",
    "CameraCalibration",
    "CallbackSink",
    "FrameExport",
    "FrameExportConfig",
    "FrameSink",
    "LocalDirSink",
]
