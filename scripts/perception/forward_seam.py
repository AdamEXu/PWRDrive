"""The forward blind wedge: where the two front cameras' images meet, and what fixes it.

    PWRDRIVE_CAMERA_RIG=ar0234_5cam uv run python scripts/perception/forward_seam.py

``coverage_geometry.py`` answers "is this bearing inside some frustum" and says yes
almost everywhere on the 5x AR0234 rig. That is the wrong question. A bumper band 4 deg
inside an image edge is clipped by the frame, loses the silhouette end that carries its
centre, and sits where Brown-Conrady distortion is largest. So this script reports the
MARGIN to the nearest image edge, not membership -- and then measures the detector
against a fine bearing sweep to show the margin is what predicts the hole.

Two variants are built and rendered end to end:

  as_built     the AR0234_MOUNTS table (front pair at +45.0 / -52.904 deg, the
               robot-code config yaws inherited from the OV2311 rig)
  fifth_fwd    the one PROPOSED mount (rear_left_out) re-aimed to 0 deg and moved to
               the front. It is the only mount that does not exist yet, so re-aiming it
               costs a bracket, not a re-mount.
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

RANGES = (1.5, 2.0, 3.0, 4.0)
SWEEP = tuple(range(-40, 41, 2))


def _half_hfov(calib) -> float:
    fx, cx = float(calib.K[0, 0]), float(calib.K[0, 2])
    return math.atan2(max(cx, calib.width - cx), fx)


def edge_margin(mounts, calib_by_cam, order) -> tuple[np.ndarray, np.ndarray]:
    """Per 1-deg bearing: (n cameras containing it, best margin to an image edge, deg).

    The mount x/y offsets are ignored -- at 2 m and beyond they move a bearing by under
    10 deg and the seam is a property of the aim, not of the plate position.
    """
    bearings = np.arange(-180, 180, 1.0)
    n_cam = np.zeros(bearings.size)
    margin = np.full(bearings.size, -180.0)
    for cam in order:
        half = math.degrees(_half_hfov(calib_by_cam[cam]))
        aim = math.degrees(mounts[cam].yaw)
        d = (bearings - aim + 180.0) % 360.0 - 180.0
        inside = np.abs(d) <= half
        n_cam += inside
        margin = np.maximum(margin, np.where(inside, half - np.abs(d), -180.0))
    return n_cam, margin


def _variant_mounts(name: str):
    import pwrdrive.render.cameras as C

    base = list(C.AR0234_MOUNTS)
    if name == "as_built":
        return tuple(base)
    out = []
    for m in base:
        if m[0] == "rear_left_out":
            out.append(("rear_left_out", 0.3127, 0.0075, 0.4747, 0.0, m[5], "PROPOSED"))
        else:
            out.append(m)
    return tuple(out)


def sweep(variant: str) -> dict[tuple[float, int], float]:
    """Nearest-detection error for an unoccluded opponent at each (range, bearing)."""
    import pwrdrive.render.cameras as C

    saved = C.AR0234_MOUNTS
    C.AR0234_MOUNTS = _variant_mounts(variant)
    try:
        from pwrdrive.assets.scene import build_visual_assets
        from pwrdrive.config.models import Alliance, Config, RenderConfig, RobotEntry
        from pwrdrive.core.sim import Sim
        from pwrdrive.perception.calibration import CALIB_RES, CAMERA_CALIB
        from pwrdrive.perception.robot_detect import (
            SIM_BAND,
            RobotDetectorConfig,
            detect_robots,
            field_static_boxes,
        )

        cfg = RobotDetectorConfig(band=SIM_BAND)
        bumps = field_static_boxes()
        robots = tuple(
            RobotEntry(name=f"r{i}", alliance=Alliance.BLUE if i == 0 else Alliance.RED,
                       start_pose=(2.0 + 1.5 * i, 1.0, 0.0), cameras=(i == 0))
            for i in range(2)
        )
        sim = Sim(Config(seed=3,
                         render=RenderConfig(meshes=True, width=CALIB_RES[0],
                                             height=CALIB_RES[1]),
                         robots=robots),
                  visual=build_visual_assets())
        sim.reset(3)
        import mujoco

        model, data, adr = sim.model, sim._data, sim._qpos_adr  # noqa: SLF001
        fr = C.FeedRenderer(sim, 0)
        mounts = C.reconciled_mounts()
        ego = (8.27, 4.0345, 0.0)
        out: dict[tuple[float, int], float] = {}
        for r in RANGES:
            for b in SWEEP:
                th = math.radians(b)
                tx, ty = ego[0] + r * math.cos(th), ego[1] + r * math.sin(th)
                for i, (x, y, yaw) in enumerate((ego, (tx, ty, th + math.pi))):
                    q = adr[i]
                    data.qpos[q : q + 3] = (x, y, data.qpos[q + 2])
                    data.qpos[q + 3 : q + 7] = (
                        math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
                mujoco.mj_forward(model, data)
                dets = []
                for cam in C.CAMERA_ORDER:
                    m = mounts[cam]
                    c, s = math.cos(ego[2]), math.sin(ego[2])
                    cxyz = np.array([ego[0] + c * m.x - s * m.y,
                                     ego[1] + s * m.x + c * m.y, m.z])
                    dets.extend(detect_robots(fr.render(cam), CAMERA_CALIB[cam], cxyz,
                                              ego[2] + m.yaw, m.pitch, cfg,
                                              ego_pose=ego, camera=cam, bumps=bumps))
                out[(r, b)] = min(
                    (float(np.linalg.norm(d.field_xy - np.array([tx, ty])))
                     for d in dets), default=float("inf"))
        fr.close()
        return out
    finally:
        C.AR0234_MOUNTS = saved


def ego_self_occlusion() -> None:
    """How much of the forward wedge is the OBSERVER'S OWN body rather than the aim.

    ``occlusion_census.py`` and ``robot_detect_eval.py`` both take the ego out of the
    ray cast (``Visibility.hide``) so that rays do not die in the chassis the camera
    sits inside. That is right for measuring what OTHER robots hide and wrong for
    measuring what the robot hides from itself, which is what is left once the aim is
    fixed. Here the ego stays in.
    """
    import mujoco

    from pwrdrive.assets.scene import build_visual_assets
    from pwrdrive.config.models import Config
    from pwrdrive.core.model import build_mjcf
    from pwrdrive.perception.robot_detect import SIM_BAND

    m = mujoco.MjModel.from_xml_string(
        build_mjcf(Config(), visual=build_visual_assets()))
    d = mujoco.MjData(m)
    for i in range(m.nbody):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or ""
        if nm.startswith("robot") and nm != "robot0" and m.body_jntadr[i] >= 0:
            d.qpos[m.jnt_qposadr[m.body_jntadr[i]]:][:3] = [0.0, 0.0, -50.0]
    b0 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "robot0")
    d.qpos[m.jnt_qposadr[m.body_jntadr[b0]]:][:3] = [8.27, 4.0345, d.qpos[
        m.jnt_qposadr[m.body_jntadr[b0]] + 2]]
    mujoco.mj_forward(m, d)
    groups = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
    gid = np.zeros(1, dtype=np.int32)
    z_band = 0.5 * (SIM_BAND.z_lo + SIM_BAND.z_hi)

    def hist_ok(hit, dist):
        return hit >= dist - 0.05

    print("\nEGO SELF-OCCLUSION of the band height, forward mount (0.313, 0.008, 0.475)")
    print(f"  {'range':>7}" + "".join(f"{b:+6d}" for b in range(-20, 21, 4)))
    org = np.array([8.27 + 0.3127, 4.0345 + 0.0075, 0.4747])
    for r in (1.5, 2.0, 3.0, 4.0, 6.0):
        row = []
        for b in range(-20, 21, 4):
            th = math.radians(b)
            tgt = np.array([8.27 + r * math.cos(th), 4.0345 + r * math.sin(th), z_band])
            dv = tgt - org
            dist = float(np.linalg.norm(dv))
            hit = mujoco.mj_ray(m, d, org, dv / dist, groups, 1, -1, gid)
            if hit < 0 or hist_ok(hit, dist):
                row.append("   ok ")
            else:
                bid = int(m.geom_bodyid[gid[0]])
                while bid > 0 and not (
                    mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bid) or ""):
                    bid = int(m.body_parentid[bid])
                nm2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bid) or "?"
                row.append(f"{nm2[:5]:>5s} ")
        print(f"  {r:7.1f}" + "".join(row))


def main() -> None:
    os.environ.setdefault("PWRDRIVE_CAMERA_RIG", "ar0234_5cam")
    import pwrdrive.render.cameras as C
    from pwrdrive.perception.calibration import CAMERA_CALIB

    for variant in ("as_built", "fifth_fwd"):
        saved = C.AR0234_MOUNTS
        C.AR0234_MOUNTS = _variant_mounts(variant)
        mounts = C.ar0234_mounts()
        C.AR0234_MOUNTS = saved
        n_cam, margin = edge_margin(mounts, CAMERA_CALIB, list(mounts))
        b = np.arange(-180, 180, 1.0)
        fwd = np.abs(b) <= 30
        print(f"\n{variant}: aims " + " ".join(
            f"{k}={math.degrees(v.yaw):+.1f}" for k, v in mounts.items()))
        print(f"  bearings in NO image           {(n_cam == 0).sum():4d} of 360")
        print(f"  bearings under 8 deg from an image edge  "
              f"{((n_cam > 0) & (margin < 8)).sum():4d} of 360")
        print(f"  worst margin in |bearing|<=30 deg  {margin[fwd].min():+.1f} deg "
              f"at {b[fwd][int(np.argmin(margin[fwd]))]:+.0f} deg")

    ego_self_occlusion()
    res = {v: sweep(v) for v in ("as_built", "fifth_fwd")}
    print("\nDETECTOR SWEEP, unoccluded opponent, ego yaw 0 "
          "(# err<0.5  o <0.75  x det >0.75  - nothing)")
    for variant, tab in res.items():
        print(f"  {variant}")
        for r in RANGES:
            row = "".join(
                "#" if tab[(r, b)] < 0.5 else "o" if tab[(r, b)] < 0.75
                else "x" if np.isfinite(tab[(r, b)]) else "-"
                for b in SWEEP)
            hit = sum(tab[(r, b)] < 0.5 for b in SWEEP)
            print(f"    r={r:4.1f}  {row}  {hit}/{len(SWEEP)}")
        tot = sum(v < 0.5 for v in tab.values())
        print(f"    bearing {SWEEP[0]:+d}..{SWEEP[-1]:+d} deg, "
              f"P(err<0.5 m) = {tot}/{len(tab)} = {tot / len(tab):.1%}")


if __name__ == "__main__":
    main()
