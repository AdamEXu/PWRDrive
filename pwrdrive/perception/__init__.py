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

from pwrdrive.perception.bridge import DEFAULT_CAMERA_ENDPOINTS, FeederSink
from pwrdrive.perception.calibration import CAMERA_CALIB, CameraCalibration
from pwrdrive.perception.frame_export import (
    CallbackSink,
    FrameExport,
    FrameExportConfig,
    FrameSink,
    LocalDirSink,
    TagVisibility,
)

# The orchestrator is exported LAZILY: it imports pwrdrive.fakerobot.autobahn_bridge,
# which imports the generated protos under THIS package — an eager import here would be
# circular (autobahn_bridge -> pwrdrive.perception.proto -> this __init__ -> orchestrator
# -> autobahn_bridge). PEP 562 __getattr__ keeps `from pwrdrive.perception import
# PerceptionStack` working without the cycle.
_LAZY = {"PerceptionStack", "PerceptionStackConfig", "run_perception_headless"}


def __getattr__(name: str):
    if name in _LAZY:
        from pwrdrive.perception import orchestrator

        return getattr(orchestrator, name)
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
