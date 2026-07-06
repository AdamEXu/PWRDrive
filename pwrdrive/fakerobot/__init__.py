"""Fake-robot NetworkTables observability layer (perception-in-the-loop, observability half).

This package lets AdvantageScope (or the dashboard) connect to ``localhost`` as if to a
real 4765 robot and watch live match/robot telemetry — but the "robot" is the PWRDrive
simulator. It publishes an NT4 SERVER from Sim ``State`` snapshots at 50 Hz, mirroring the
real robot's AdvantageKit ``/AdvantageKit/RealOutputs/...`` topic layout
(``docs/ground_truth/robot_code.md``) and the dashboard-consumed
``/matchhud/state/...`` topics (``docs/ground_truth/dashboard_assets.md``).

Design boundaries:
  * The server consumes ``State`` snapshots exactly like the render pipeline does — a
    read-only, latest-wins hand-off on a background thread. It NEVER touches the physics
    hot path, the live ``MjData``, or the sim RNG streams, so determinism (DESIGN §3.1)
    is untouched whether ``--nt`` is on or off.
  * TWO honest pose channels are published with clear provenance:
      - ``Odometry/Pose``  = the fake-robot ODOMETRY ESTIMATE (integrated chassis
        velocities with configurable drift/noise — NOT ground truth; see
        :mod:`pwrdrive.fakerobot.odometry`).
      - ``Global/TruePose`` = sim GROUND TRUTH, clearly labelled TRUE (comparison overlay).
      - ``Global/pose``     = the real robot's extrapolator-pose topic. Published ONLY from
        an injectable :class:`~pwrdrive.fakerobot.external_pose.ExternalPoseSource` (stub
        now; the real pos-extrapolator subscription plugs in later — the seam is documented
        in that module and in ``README.md``).

Purity: this package is a ``core`` CONSUMER (like ``render``); ``core`` never imports it.
"""

from __future__ import annotations

from pwrdrive.fakerobot.external_pose import ExternalPoseSource, NullExternalPoseSource
from pwrdrive.fakerobot.odometry import OdometryConfig, OdometryIntegrator

__all__ = [
    "ExternalPoseSource",
    "NullExternalPoseSource",
    "OdometryConfig",
    "OdometryIntegrator",
]
