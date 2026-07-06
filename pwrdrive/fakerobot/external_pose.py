"""The ExternalPoseSource seam — where the real pos-extrapolator plugs in later.

The real robot's authoritative field pose comes from its **pos-extrapolator** — an EKF that
fuses wheel odometry with AprilTag detections and publishes an extrapolated pose on
``/AdvantageKit/RealOutputs/Global/pose`` (robot_code.md §2:
``GlobalPosition.Get()`` -> ``Pose2d(x, y, Rotation2d(dir.x, dir.y))``; enabled sources
``[ODOMETRY, APRIL_TAG]``; 0.02 s send period; EKF init ``[14.437, 4.781, 0.0]``).

In the perception-in-the-loop system, that extrapolator will eventually run against the
sim's real camera feeds (the parallel real-Pi-pipeline half). Until it does, the NT server
must NOT invent a ``Global/pose`` — publishing sim ground truth there would be a LIE about
provenance (it is the whole point of this layer that odometry drifts and the fused pose is
the honest estimator output). So ``Global/pose`` is published ONLY when an
:class:`ExternalPoseSource` supplies a value; the default source supplies nothing and the
topic simply stays absent, which reads correctly in AdvantageScope as "no fused pose yet".

Integration contract (the seam). When the pos-extrapolator lands, implement
:class:`ExternalPoseSource`:

    class ExtrapolatorPoseSource(ExternalPoseSource):
        def poll(self, robot_index: int, now_us: int) -> ExternalPose | None:
            # subscribe to the extrapolator's output (NT, IPC, thrift, shared mem, ...),
            # return the latest fused Pose2d for `robot_index`, or None if stale/unfixed.

and pass an instance to :class:`~pwrdrive.fakerobot.nt_server.FakeRobotNTServer`
(``external_pose=...``). The server calls ``poll`` once per publish tick per robot and, on a
non-None return, publishes it to ``Global/pose`` (struct ``Pose2d`` + the double-array
fallback), tagged with the returned timestamp so AdvantageScope's pose-freshness (250 ms,
robot_code.md §6) behaves like the real robot's.

Purity: stdlib only. No NT, no wpimath, no mujoco — this is a plain interface + data record
so it can be imported and unit-tested anywhere.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class ExternalPose:
    """A fused field pose from an external estimator (the pos-extrapolator).

    Frame is WPILib blue-origin (same as the sim ``State.robot_pose``): ``x``/``y`` metres,
    ``yaw`` radians CCW-positive. ``timestamp_us`` is the estimator's own capture time in
    microseconds (NT server time base, ``ntcore._now()``); ``None`` means "use server now".
    """

    x: float
    y: float
    yaw: float
    timestamp_us: int | None = None


@runtime_checkable
class ExternalPoseSource(Protocol):
    """The injectable seam for the real pos-extrapolator's fused pose (``Global/pose``).

    Implement this to feed the extrapolator's output into the fake-robot NT layer. The
    server polls it once per publish tick per robot; return the latest fused pose for that
    robot, or ``None`` when there is no fresh fix (the topic is then not updated this tick,
    exactly like a real robot that has lost its AprilTag lock)."""

    def poll(self, robot_index: int, now_us: int) -> ExternalPose | None:
        """Return the newest fused pose for ``robot_index`` (or ``None`` if none/stale).

        ``now_us`` is the server's current NT time (microseconds) for staleness decisions.
        Must be cheap and non-blocking — it runs on the publisher thread at 50 Hz."""
        ...


class NullExternalPoseSource:
    """Default no-op source: never supplies a fused pose, so ``Global/pose`` stays absent.

    This is the correct behavior until the pos-extrapolator is wired in — the honest signal
    is "no fused pose available", not sim ground truth masquerading as the estimator."""

    def poll(self, robot_index: int, now_us: int) -> ExternalPose | None:  # noqa: ARG002
        return None
