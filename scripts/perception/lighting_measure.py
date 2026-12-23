"""Measure how the scene's lighting model behaves, and what the alternatives cost.

Probes, each reproducible on its own:

    uv run python scripts/perception/lighting_measure.py inventory
    uv run python scripts/perception/lighting_measure.py incidence
    uv run python scripts/perception/lighting_measure.py evenness
    uv run python scripts/perception/lighting_measure.py cost
    uv run python scripts/perception/lighting_measure.py frames

``inventory``  what light sources the compiled MJCF actually contains.
``incidence``  luminance of one fixed surface as the camera moves around it. A
               camera-attached headlight makes the world's brightness track the camera;
               a fixed rig does not. This is the pathology, as a number.
``evenness``   carpet luminance on a grid: how flat the fixed rig lights the field.
``cost``       ms/frame at 800x600 for each rig, with and without shadow maps.
``frames``     writes PNGs for eyeballing.

Every rig is a real ``Lighting`` config, so what is measured here is what the sim ships.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import mujoco
import numpy as np

from pwrdrive.assets.scene import build_visual_assets
from pwrdrive.config.models import Config, Lighting, RenderConfig, RobotEntry
from pwrdrive.core.model import build_mjcf, load_field

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "docs" / "img" / "lighting"
RES = (800, 600)
FIELD = REPO / "assets" / "field" / "rebuilt_2026_v2.toml"
TAG_JSON = REPO / "assets" / "field" / "2026-rebuilt-welded.json"

_VISUAL = None


def _visual():
    global _VISUAL
    if _VISUAL is None:
        _VISUAL = build_visual_assets(tag_json=TAG_JSON)
    return _VISUAL


def _model(lt: Lighting, res=RES) -> mujoco.MjModel:
    cfg = Config(
        seed=7,
        robots=(RobotEntry(name="r0", cameras=True, start_pose=(7.0, 4.0, 0.0)),),
        render=RenderConfig(meshes=True, width=res[0], height=res[1], lighting=lt),
    )
    return mujoco.MjModel.from_xml_string(build_mjcf(cfg, visual=_visual()))


def _luma(img: np.ndarray) -> float:
    f = img.astype(np.float64)
    return float((0.2126 * f[..., 0] + 0.7152 * f[..., 1] + 0.0722 * f[..., 2]).mean())


HEADLIGHT = Lighting(mode="headlight")
SHIPPED = Lighting()


def rigs() -> dict[str, Lighting]:
    def shadowed(n: int, **kw) -> Lighting:
        return SHIPPED.model_copy(update={"shadows": True, "shadow_casters": n, **kw})

    return {
        "headlight (was)": HEADLIGHT,
        "overhead, no shadow (ships)": SHIPPED,
        "overhead, 1 caster @2048": shadowed(1),
        "overhead, 1 caster @1024": shadowed(1, shadowsize=1024),
        "overhead, 1 caster @4096": shadowed(1, shadowsize=4096),
        "overhead, 2 casters @2048": shadowed(2),
        "overhead, 4 casters @2048": shadowed(4),
        "overhead, 8 casters @2048": shadowed(8),
        "overhead @6m, no shadow": SHIPPED.model_copy(update={"height": 6.0}),
        "overhead @12m, no shadow": SHIPPED.model_copy(update={"height": 12.0}),
    }


def inventory() -> None:
    for name, lt in (("HEADLIGHT", HEADLIGHT), ("SHIPPED", SHIPPED)):
        m = _model(lt)
        print(f"{name}: nlight={m.nlight} shadowsize={m.vis.quality.shadowsize}")
        for i in range(m.nlight):
            print(
                f"    {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_LIGHT, i)} "
                f"pos={np.round(m.light_pos[i], 2)} castshadow={m.light_castshadow[i]}"
            )
    m = _model(HEADLIGHT)
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MATERIAL, i) or "" for i in range(m.nmat)]
    em = {
        n: round(float(m.mat_emission[i]), 3)
        for i, n in enumerate(names)
        if m.mat_emission[i] > 0
    }
    tags = sorted({v for k, v in em.items() if k.startswith("mat_tag")})
    print(f"emissive materials: {len(em)} ({sum(k.startswith('mat_tag') for k in em)} tags)")
    print(f"tag emission values: {tags}")
    fd = load_field(FIELD)
    print(f"field: {fd.length} x {fd.width} m")


def _hub_face() -> tuple[float, float, float]:
    hub = load_field(FIELD).raw["hubs"][0]
    return hub["center"][0] - hub["half"][0], hub["center"][1], 1.0


def _orbit(m: mujoco.MjModel, angles: list[float]) -> list[tuple[float, float]]:
    """Luminance of ONE hub face patch as the camera swings in azimuth at fixed range.

    The face is the hub's -x face, so MuJoCo azimuth 0 (camera on the -x side, looking
    +x) is dead-on incidence. World, surface and range are identical every frame.
    """
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    fx, fy, fz = _hub_face()
    r = mujoco.Renderer(m, height=RES[1], width=RES[0])
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [fx, fy, fz]
    cam.distance = 3.0
    cam.elevation = 0.0
    out = []
    for a in angles:
        cam.azimuth = a
        r.update_scene(d, camera=cam)
        img = r.render()
        h, w, _ = img.shape
        out.append((a, _luma(img[h // 2 - 50 : h // 2 + 50, w // 2 - 50 : w // 2 + 50])))
    r.close()
    return out


def _carpet_tilt(m: mujoco.MjModel, elevs: list[float]) -> list[tuple[float, float]]:
    """Luminance of ONE carpet patch as the camera tilts from overhead to grazing.

    The carpet normal is +z, so elevation -90 is dead-on and -20 is 70 deg incidence. A
    Lambertian surface under fixed lights is view-independent, so this should be flat;
    under a headlight it must fall off as cos(incidence).
    """
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, height=300, width=300)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [8.27, 1.6, 0.0]  # open carpet, clear of hub / bump / trench
    cam.distance = 2.5
    cam.azimuth = 90.0
    out = []
    for e in elevs:
        cam.elevation = e
        r.update_scene(d, camera=cam)
        out.append((e, _luma(r.render()[140:160, 140:160])))
    r.close()
    return out


def incidence() -> None:
    angles = [0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
    elevs = [-90.0, -75.0, -60.0, -45.0, -30.0, -20.0]
    for label, probe, args in (
        ("hub -x face, camera swung in azimuth (deg) at 3 m", _orbit, angles),
        ("open carpet, camera tilted (elevation deg) at 2.5 m", _carpet_tilt, elevs),
    ):
        print(label + ":")
        for name, lt in rigs().items():
            vals = probe(_model(lt), args)
            lo, hi = min(v for _, v in vals), max(v for _, v in vals)
            s = "  ".join(f"{a:.0f}:{v:5.1f}" for a, v in vals)
            print(f"  {name:30s} {s}   swing {hi / max(lo, 1e-6):.2f}x")
        print()


def _grid_luma(m: mujoco.MjModel) -> np.ndarray:
    fd = load_field(FIELD)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, height=200, width=200)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.elevation = -90.0
    cam.azimuth = 90.0
    cam.distance = 2.0
    vals = []
    for x in np.linspace(1.5, fd.length - 1.5, 9):
        for y in np.linspace(1.2, fd.width - 1.2, 5):
            cam.lookat[:] = [x, y, 0.0]
            r.update_scene(d, camera=cam)
            vals.append(_luma(r.render()[80:120, 80:120]))
    r.close()
    return np.array(vals)


def evenness() -> None:
    """Illumination uniformity, sampled straight down onto a grid of carpet points.

    Raw luminance mixes illumination with albedo (tape, bump ramps and curbs fall inside
    the grid), so the grid is first filtered to the points the headlight render agrees
    are plain carpet — under a headlight every sample has identical camera geometry, so
    its spread there is albedo alone.
    """
    ref = _grid_luma(_model(HEADLIGHT))
    keep = np.abs(ref - np.median(ref)) / np.median(ref) < 0.06
    print(f"plain-carpet grid points: {int(keep.sum())}/{len(ref)}")
    for name, lt in rigs().items():
        v = _grid_luma(_model(lt))[keep]
        print(
            f"  {name:30s} carpet luma mean {v.mean():6.1f} min {v.min():5.1f} "
            f"max {v.max():5.1f}   max/min {v.max() / max(v.min(), 1e-6):.2f}"
        )


def _bench(m: mujoco.MjModel, cam_name: str, n: int = 40, res=RES) -> tuple[float, float]:
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, height=res[1], width=res[0])
    cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    for _ in range(8):
        r.update_scene(d, camera=cid)
        r.render()
    ts, last = [], None
    for _ in range(n):
        t0 = time.perf_counter()
        r.update_scene(d, camera=cid)
        last = r.render()
        ts.append((time.perf_counter() - t0) * 1e3)
    r.close()
    return float(np.median(ts)), _luma(last)


def cost() -> None:
    print("onboard camera feed, 800x600:")
    for name, lt in rigs().items():
        ms, lum = _bench(_model(lt), "robot0_cam_front")
        print(f"  {name:30s} {ms:6.2f} ms/frame   mean luma {lum:6.1f}")
    td = (1600, 900)
    print("\ntop-down ortho view, 1600x900:")
    for name in ("headlight (was)", "overhead, no shadow (ships)", "overhead, 1 caster @2048"):
        ms, lum = _bench(_model(rigs()[name], res=td), "topdown", res=td)
        print(f"  {name:30s} {ms:6.2f} ms/frame   mean luma {lum:6.1f}")
    # mjRND_SHADOW is a per-SCENE flag, so one shadow-casting model can serve a shadowed
    # feed renderer and an unshadowed top-down renderer at the same time.
    m = _model(rigs()["overhead, 8 casters @2048"], res=td)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, height=td[1], width=td[0])
    cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "topdown")
    ts = []
    for k in range(48):
        t0 = time.perf_counter()
        r.update_scene(d, camera=cid)
        r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        r.render()
        if k >= 8:
            ts.append((time.perf_counter() - t0) * 1e3)
    r.close()
    print(f"  {'8-caster model, RND_SHADOW off':30s} {np.median(ts):6.2f} ms/frame")


def frames() -> None:
    from PIL import Image

    OUT.mkdir(parents=True, exist_ok=True)
    keep = {
        "headlight (was)": "headlight",
        "overhead, no shadow (ships)": "overhead_noshadow",
        "overhead, 1 caster @2048": "overhead_shadow1",
        "overhead, 8 casters @2048": "overhead_shadow8",
    }
    for name, slug in keep.items():
        m = _model(rigs()[name])
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        r = mujoco.Renderer(m, height=RES[1], width=RES[0])
        for cam in ("robot0_cam_front_left", "robot0_cam_rear_left"):
            cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, cam)
            r.update_scene(d, camera=cid)
            Image.fromarray(r.render()).save(OUT / f"{slug}_{cam}.png")
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [7.2, 4.0, 0.4]
        cam.distance = 5.0
        cam.elevation = -20.0
        cam.azimuth = 140.0
        r.update_scene(d, camera=cam)
        Image.fromarray(r.render()).save(OUT / f"{slug}_oblique.png")
        r.close()
    print(f"wrote frames under {OUT}")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "inventory"
    {
        "inventory": inventory,
        "incidence": incidence,
        "evenness": evenness,
        "cost": cost,
        "frames": frames,
    }[which]()
