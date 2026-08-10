"""Visual-asset assembly for the MuJoCo scene (build step 5).

Gathers everything the visual layer needs — prepared mesh OBJ paths + group metadata,
reconciled camera mounts, and rendered AprilTag panel textures — into a plain-data
``VisualAssets`` bundle that ``core.model`` consumes to emit the ``<asset>`` block and
visual geoms. This lives OUTSIDE ``core`` on purpose: it imports the mesh loader
(``fast_simplification``) and the camera-mount tables, so ``core.model`` stays pure —
it only ever manipulates the plain dicts/paths handed to it here (no import of
``assets``/``render`` from within ``core``; the dependency points the right way).

The tag textures are written to PNG once (content-addressed under the build dir) so
MuJoCo can load them as file textures; the AprilTag bitmaps are generated pure-Python
(``pwrdrive.assets.apriltags``), no external tag library at runtime.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from pwrdrive.assets import apriltags
from pwrdrive.assets.meshes import DEFAULT_BUILD_DIR, LoadedAssets, prepare_asset


@dataclass(frozen=True)
class VisualMeshPart:
    """One single-color piece of a group: an MJCF asset name, its OBJ, and its CAD color."""

    name: str  # MJCF <mesh> name
    file: str  # absolute OBJ path
    rgba: tuple[float, float, float, float]  # CAD baseColorFactor
    triangles: int


@dataclass(frozen=True)
class VisualMesh:
    """One prepared visual mesh group, as its per-material parts."""

    name: str  # MJCF asset-name prefix
    parts: tuple[VisualMeshPart, ...]
    group: str  # source group key
    frame: str
    triangles: int
    meta: dict


@dataclass(frozen=True)
class CameraMountData:
    """Pure camera-mount data for a single camera (no renderer dependency)."""

    name: str  # camera short name, e.g. "front_left"
    pos: tuple[float, float, float]  # (x, y, z) in robot body frame
    quat: tuple[float, float, float, float]  # (w, x, y, z)
    fovy_deg: float


@dataclass(frozen=True)
class TagPanel:
    """A rendered AprilTag panel: WPILib pose (blue-corner frame) + its texture PNG."""

    tag_id: int
    pos: tuple[float, float, float]
    yaw: float  # rad about z (tag faces +normal)
    texture_png: str  # absolute path to the panel texture


@dataclass(frozen=True)
class VisualAssets:
    """Everything the visual MJCF needs. Plain data; safe for core.model to consume."""

    field_meshes: list[VisualMesh] = field(default_factory=list)
    robot_meshes: dict[str, VisualMesh] = field(default_factory=dict)  # group -> mesh
    robot_groups: dict[str, dict] = field(default_factory=dict)  # group -> manifest meta
    camera_mounts: list[CameraMountData] = field(default_factory=list)
    tag_panels: list[TagPanel] = field(default_factory=list)
    tag_quad_obj: str = ""  # shared tag-panel quad mesh path (UV-mapped slab)
    stats: dict = field(default_factory=dict)


# --- AprilTag panel geometry (2026 "36h11-6.5in" variant) ---------------------------
# manual.md §7: each MARKER is 8.125 in (20.64 cm) square, centered on a 10.5 in
# (26.67 cm) white polycarbonate PANEL. The 8.125 in marker is the full 10x10-module
# printed bitmap (1-module white quiet zone + 1-module black frame + 6x6 data):
# 20.64 cm / 10 modules = 2.064 cm/module, so the BLACK-FRAME outer edge — the square
# the apriltag detector's corners land on, and what the team's detection config means
# by `tag_size` — is 8 modules = 6.5 in = 0.1651 m ("36h11-6.5in", standard FRC sizing).
# The panel texture therefore renders the 10-module bitmap over the CENTRAL
# 20.64/26.67 of the quad, white elsewhere.
#
# (History: the first cut stretched the 10-module bitmap over the whole 26.67 cm panel,
# making the black frame 21.3 cm — 1.29x the configured tag_size — which biased the
# real pipeline's PnP distances ~23% short. Caught by the perception E2E, perception_plan
# §8; these sizes are the manual-faithful ones that make the real detector's PnP metric.)
TAG_PANEL_M = 0.2667  # 10.5 in white polycarbonate panel (the rendered quad)
TAG_ACTIVE_M = 0.2064  # 8.125 in printed marker bitmap (incl. its white quiet zone)
TAG_BLACK_M = 0.1651  # 6.5 in black-frame outer edge == detector config tag_size


def _tag_texture_dir(build_dir: Path) -> Path:
    d = Path(build_dir) / "tags"
    d.mkdir(parents=True, exist_ok=True)
    return d


def tag_quad_obj(build_dir: Path) -> Path:
    """Write (once) the shared tag-panel quad mesh + return its path.

    MuJoCo does not map a 2D texture onto a primitive box face, so each tag panel is a
    thin double-sided slab MESH carrying explicit UVs (verified: the texture maps
    correctly this way, unlike a box). The slab lies in the body Y-Z plane facing +X (the
    tag normal); the front face is UV-mapped to the full panel texture. One shared mesh
    is instanced by every tag panel (they differ only by material)."""
    half = TAG_PANEL_M / 2.0
    d = 0.001  # slab half-thickness (gives the mesh nonzero volume for MuJoCo compile)
    out = _tag_texture_dir(build_dir) / "tag_panel_quad.obj"
    lines = [
        "# pwrdrive tag panel quad (Y-Z plane, +X normal, UV front face)",
        "o tag_panel",
        f"v {d:.4f} {-half:.4f} {-half:.4f}",
        f"v {d:.4f} {half:.4f} {-half:.4f}",
        f"v {d:.4f} {half:.4f} {half:.4f}",
        f"v {d:.4f} {-half:.4f} {half:.4f}",
        f"v {-d:.4f} {-half:.4f} {-half:.4f}",
        f"v {-d:.4f} {half:.4f} {-half:.4f}",
        f"v {-d:.4f} {half:.4f} {half:.4f}",
        f"v {-d:.4f} {-half:.4f} {half:.4f}",
        "vt 0 0",
        "vt 1 0",
        "vt 1 1",
        "vt 0 1",
        # front (+X) face, UV-mapped to the whole texture
        "f 1/1 2/2 3/3",
        "f 1/1 3/3 4/4",
        # back (-X) face
        "f 5/1 7/3 6/2",
        "f 5/1 8/4 7/3",
        # thin edges (untextured, tiny)
        "f 1/1 5/1 8/4",
        "f 1/1 8/4 4/4",
        "f 2/2 3/3 7/3",
        "f 2/2 7/3 6/2",
        "f 1/1 2/2 6/2",
        "f 1/1 6/2 5/1",
        "f 4/4 3/3 7/3",
        "f 4/4 7/3 8/4",
    ]
    out.write_text("\n".join(lines) + "\n")
    return out


def _write_tag_texture(build_dir: Path, tag_id: int) -> Path:
    """Write (once) the panel texture PNG for ``tag_id`` and return its path.

    The texture maps over the full 26.67 cm panel quad, so the 10-module marker bitmap
    (400x400 px at 40 px/module = 20.64 cm) is centered on a white canvas sized to the
    panel/marker ratio — this is what makes the rendered black frame exactly the 0.1651 m
    ``tag_size`` the real detection config assumes (see the sizing block above). The
    filename carries a ``_10p5in`` suffix so build caches holding the old full-bleed
    (oversized-tag) textures regenerate instead of being reused."""
    out = _tag_texture_dir(build_dir) / f"tag36h11_{tag_id:02d}_10p5in.png"
    if out.exists() and out.stat().st_size > 0:
        return out
    rgb = apriltags.tag_rgb(tag_id, scale=40, border=True)  # 400x400 marker bitmap
    marker_px = rgb.shape[0]
    panel_px = int(round(marker_px * TAG_PANEL_M / TAG_ACTIVE_M))  # 517 px
    lo = (panel_px - marker_px) // 2
    canvas = np.full((panel_px, panel_px, 3), 255, dtype=np.uint8)
    canvas[lo : lo + marker_px, lo : lo + marker_px] = rgb
    _save_png(canvas, out)
    return out


def _save_png(rgb: np.ndarray, path: Path) -> None:
    """Save an (H, W, 3) uint8 RGB array as PNG without a display (pygame image path)."""
    import pygame

    surf = pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))
    pygame.image.save(surf, str(path))


def load_tag_poses(tag_json: str | Path) -> list[tuple[int, tuple[float, float, float], float]]:
    """Read the WPILib tag map: (id, (x, y, z), yaw_rad) in the blue-corner frame.

    The json stores each tag's pose as a translation + a quaternion; the tags are
    vertical panels whose facing yaw is the z-rotation of that quaternion. Blue-corner
    frame == the field toml / MJCF field frame, so poses drop in directly.
    """
    data = json.loads(Path(tag_json).read_text())
    out: list[tuple[int, tuple[float, float, float], float]] = []
    for t in data["tags"]:
        tr = t["pose"]["translation"]
        q = t["pose"]["rotation"]["quaternion"]
        w, x, y, z = q["W"], q["X"], q["Y"], q["Z"]
        yaw = float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))
        out.append((int(t["ID"]), (float(tr["x"]), float(tr["y"]), float(tr["z"])), yaw))
    return out


def _mesh_from_group(prefix: str, la: LoadedAssets) -> dict[str, VisualMesh]:
    meshes: dict[str, VisualMesh] = {}
    for key, g in la.groups.items():
        name = f"{prefix}_{key}"
        meshes[key] = VisualMesh(
            name=name,
            parts=tuple(
                VisualMeshPart(
                    name=f"{name}__p{p.index:02d}",
                    file=str(p.obj_path),
                    rgba=p.rgba,
                    triangles=p.triangles,
                )
                for p in g.parts
                if p.triangles > 0
            ),
            group=key,
            frame=g.frame,
            triangles=g.triangles,
            meta=g.meta,
        )
    return meshes


def build_visual_assets(
    *,
    tag_json: str | Path | None = None,
    build_dir: Path = DEFAULT_BUILD_DIR,
    include_robot: bool = True,
    include_field: bool = True,
    include_tags: bool = True,
    force: bool = False,
) -> VisualAssets:
    """Prepare all visual assets (decimating meshes on first run, cached after).

    Camera mounts are imported lazily from ``render.cameras`` (its ``FeedRenderer``
    pulls in mujoco, but the mount tables/math are pure) so this module has no hard
    render dependency at import time.
    """
    from pwrdrive.render.cameras import CAMERA_ORDER, reconciled_mounts

    build_dir = Path(build_dir)
    stats: dict = {}
    field_meshes: list[VisualMesh] = []
    robot_meshes: dict[str, VisualMesh] = {}
    robot_groups: dict[str, dict] = {}

    if include_field:
        fla = prepare_asset("field", build_dir, force=force)
        field_meshes = list(_mesh_from_group("field", fla).values())
        stats["field"] = {
            "src_triangles": fla.src_triangles,
            "out_triangles": fla.out_triangles,
        }
    if include_robot:
        rla = prepare_asset("robot", build_dir, force=force)
        robot_meshes = _mesh_from_group("robot", rla)
        robot_groups = {k: g.meta for k, g in rla.groups.items()}
        stats["robot"] = {
            "src_triangles": rla.src_triangles,
            "out_triangles": rla.out_triangles,
        }

    mounts = reconciled_mounts()
    camera_mounts = [
        CameraMountData(
            name=name,
            pos=(m.x, m.y, m.z),
            quat=m.quat(),
            fovy_deg=m.fovy_deg,
        )
        for name in CAMERA_ORDER
        for m in [mounts[name]]
    ]

    tag_panels: list[TagPanel] = []
    quad_path = ""
    if include_tags and tag_json is not None:
        quad_path = str(tag_quad_obj(build_dir))
        for tid, pos, yaw in load_tag_poses(tag_json):
            if not 1 <= tid <= 40:
                continue
            tex = _write_tag_texture(build_dir, tid)
            tag_panels.append(TagPanel(tag_id=tid, pos=pos, yaw=yaw, texture_png=str(tex)))

    return VisualAssets(
        field_meshes=field_meshes,
        robot_meshes=robot_meshes,
        robot_groups=robot_groups,
        camera_mounts=camera_mounts,
        tag_panels=tag_panels,
        tag_quad_obj=quad_path,
        stats=stats,
    )
