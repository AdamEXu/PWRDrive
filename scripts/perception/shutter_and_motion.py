"""Motion artefacts the sensor swap does and does not remove.

Rolling-shutter skew, exposure smear and inter-camera time offset at the drivetrain's
real peak rates, for the old and new modules.

    uv run python scripts/perception/shutter_and_motion.py
"""

from __future__ import annotations

import math

from pwrdrive.perception.calibration import (
    AR0234,
    AR0234_LENS,
    OV2311,
    OV2311_CALIB,
    paraxial_focal_px,
)

YAW_RATE = 7.6045  # rad/s, RobotParams.max_omega (config/models.py:191)
LIN_SPEED = 4.412  # m/s, measured peak (config/models.py:171)
EXPOSURES_MS = (1.0, 2.0, 5.0, 10.0)


def skew(f_px: float, rows: int, readout_ms: float, omega: float) -> tuple[float, float]:
    """(shear angle deg, top-to-bottom pixel shear) for a rolling shutter."""
    ang = omega * readout_ms / 1000.0
    return math.degrees(ang), f_px * math.tan(ang)


def main():
    print(f"drivetrain peak yaw {YAW_RATE} rad/s = {math.degrees(YAW_RATE):.0f} deg/s; "
          f"peak linear {LIN_SPEED} m/s")
    f_old = OV2311_CALIB["front_left"].K[0, 0]
    f_new = paraxial_focal_px(AR0234, AR0234_LENS, AR0234.native_res)
    print(f"fx: OV2311 @800x600 = {f_old:.1f} px; AR0234 @1920x1200 = {f_new:.1f} px")
    print()

    print("=" * 76)
    print("1. ROLLING-SHUTTER SKEW THE SWAP REMOVES")
    print("=" * 76)
    print(f"  {OV2311.name}: global_shutter={OV2311.global_shutter}  "
          f"({OV2311.source})")
    print(f"  {AR0234.name}: global_shutter={AR0234.global_shutter}")
    print("  Both sensors are GLOBAL shutter -> skew removed by the upgrade = 0.000 deg,")
    print("  0.0 px, at every rate. The premise that the old rig rolled is false.")
    print()
    print("  For reference, what a ROLLING sensor of the same size would have cost at")
    print(f"  {math.degrees(YAW_RATE):.0f} deg/s yaw (full-frame readout t_ro):")
    print(f"    {'t_ro':>7} {'shear (deg)':>12} {'OV2311 px':>11} {'AR0234 px':>11}")
    for t_ro in (5.0, 10.0, 16.7, 20.0, 33.3):
        a, px_old = skew(f_old, 600, t_ro, YAW_RATE)
        _, px_new = skew(f_new, 1200, t_ro, YAW_RATE)
        print(f"    {t_ro:6.1f}ms {a:12.2f} {px_old:11.1f} {px_new:11.1f}")

    print()
    print("=" * 76)
    print("2. WHAT THE SWAP DOES NOT REMOVE: EXPOSURE SMEAR")
    print("=" * 76)
    print("  Global shutter freezes the frame's GEOMETRY, not the scene. Every pixel")
    print("  still integrates for the exposure, so a yawing robot smears uniformly.")
    print(f"    {'exposure':>9} {'smear (deg)':>12} {'OV2311 px':>11} {'AR0234 px':>11}"
          f" {'lin. smear':>11}")
    for t in EXPOSURES_MS:
        ang = YAW_RATE * t / 1000.0
        print(f"    {t:8.1f}ms {math.degrees(ang):12.2f} "
              f"{f_old * math.tan(ang):11.1f} {f_new * math.tan(ang):11.1f} "
              f"{LIN_SPEED * t / 1000.0 * 1000:10.1f}mm")
    print("  The B0495 lens is F2.5; the B0322 datasheet does not publish an F number,")
    print("  so the light-gathering comparison is UNRESOLVED. What is certain: the AR0234")
    print("  is 1/2.6\" against 1/2.9\" at the same 3 um pitch (2.3 MP vs 2.0 MP of the same")
    print("  size pixel), and a Bayer CFA costs roughly a stop against mono. Exposure time")
    print("  at equal SNR is the real motion variable, and it is not settled on paper.")

    print()
    print("=" * 76)
    print("3. INTER-CAMERA TIME OFFSET (unsynchronised UVC cameras)")
    print("=" * 76)
    print("  Neither module is externally triggered on this rig, so two cameras' frames")
    print("  are up to one frame period apart. Bearing disagreement at peak yaw:")
    for fps, tag in ((50.0, "AR0234 1920x1200"), (80.0, "AR0234 960x600"),
                     (100.0, "OV2311 800x600 (robot_code.md:142)")):
        dt = 1.0 / fps
        print(f"    {tag:<38} {1000 * dt:5.1f} ms -> "
              f"{math.degrees(YAW_RATE * dt):5.2f} deg, {LIN_SPEED * dt * 1000:5.0f} mm")
    print("  A stereo/multi-view fuse across cameras must timestamp per camera; the")
    print("  AR0234 modules DO expose an external trigger on the MIPI variants but the")
    print("  USB3 B0495 does not, so software timestamping is the only lever here.")


if __name__ == "__main__":
    main()
