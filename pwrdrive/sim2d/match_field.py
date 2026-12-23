"""The field, the robots' bodies and the contact constants, read off MuJoCo's compiled model, so
that there is no second copy of any of them."""

from __future__ import annotations

import math

import numpy as np

from pwrdrive.config.models import Config

from . import match_physics as mp


def compiled(config: Config):
    """The model `core.sim.Sim` would build, with one ball."""
    from pwrdrive.core.model import build_model

    fuel = config.fuel.model_copy(
        update=dict(pool_size=1, depot_count=0, chute_count=0, preload=0)
    )
    render = config.render.model_copy(update={"meshes": False})
    return build_model(config.model_copy(update={"fuel": fuel, "render": render}))


def _matrix(q) -> np.ndarray:
    R = np.empty(9)
    mp.sh.matrix(np.asarray(q, float), R)
    R[np.abs(R) < 1e-12] = 0.0
    return R


def scene(model) -> mp.Scene:
    keep = [
        g for g in range(model.ngeom)
        if model.geom_type[g] == 6 and not model.geom(g).name.startswith("robot")
    ]  # fmt: skip
    if len(keep) > 64:
        raise ValueError(f"{len(keep)} boxes on the field, and a cell's mask holds 64")
    pos = np.array([model.geom_pos[g] + model.body_pos[model.geom_bodyid[g]] for g in keep])
    half = np.array([model.geom_size[g] for g in keep])
    rot = np.array([_matrix(model.geom_quat[g]) for g in keep])
    names = [model.geom(g).name for g in keep]
    kind = np.array(
        [
            mp.BUMP if n.startswith("bump_") else mp.CURB if "_curb" in n
            else mp.CEILING if n.endswith("_ceiling") else mp.STRUCTURE
            for n in names
        ]
    )  # fmt: skip
    reach = np.abs(rot.reshape(-1, 3, 3)) @ half[:, :, None]
    low, high = pos - reach[..., 0], pos + reach[..., 0]
    length, width = model.geom("carpet").pos[:2] * 2
    nx, ny = math.ceil((length + 0.6) / mp.CELL), math.ceil((width + 0.6) / mp.CELL)
    cells = np.zeros(nx * ny, np.uint64)
    r = mp.BALL_R + 1e-6
    for o in range(len(keep)):
        for cx in range(nx):
            for cy in range(ny):
                x0 = -math.inf if cx == 0 else cx * mp.CELL - 0.3
                y0 = -math.inf if cy == 0 else cy * mp.CELL - 0.3
                x1 = math.inf if cx == nx - 1 else (cx + 1) * mp.CELL - 0.3
                y1 = math.inf if cy == ny - 1 else (cy + 1) * mp.CELL - 0.3
                if (x0 < high[o, 0] + r and x1 > low[o, 0] - r
                        and y0 < high[o, 1] + r and y1 > low[o, 1] - r):  # fmt: skip
                    cells[cx * ny + cy] |= np.uint64(1) << np.uint64(o)
    masks = np.array([model.geom_contype[g] for g in keep])
    return mp.Scene(
        pos=pos, half=half, rot=rot, robot=kind != mp.CURB, arm=(masks & 2) > 0, kind=kind,
        low=low, high=high, cells=cells, nx=nx, ny=ny,
    )  # fmt: skip


def _contact(model, g) -> list[float]:
    r, i = model.geom_solref[g], model.geom_solimp[g]
    mu = model.geom_friction[g][0] if model.geom_condim[g] == 3 else 0.0
    return [r[0], r[1], i[0], i[1], i[2], mu]


def body(model, config: Config) -> mp.Body:
    rp = config.robot_params
    box, wheel = model.geom("robot0_box"), model.geom("robot0_wheel0")
    arm, ball = model.geom("robot0_intake"), model.geom("fuel0_geom")
    fuel = model.body("fuel0")
    pair = [
        p for p in range(model.npair)
        if {int(model.pair_geom1[p]), int(model.pair_geom2[p])} == {box.id, ball.id}
    ]  # fmt: skip
    table = np.array([_contact(model, g.id) for g in (box, wheel, arm, ball)] + [[0.0] * 6] * 2)
    r, i = model.pair_solref[pair[0]], model.pair_solimp[pair[0]]
    table[mp.P_BALL_BOX] = [r[0], r[1], i[0], i[1], i[2], 0.0]
    table[mp.P_WHEEL_BOX] = 0.5 * (table[mp.P_BOX] + table[mp.P_WHEEL])
    half = np.array(box.size)
    return mp.Body(
        half=half, centre=np.array(box.pos), wheel_r=float(wheel.size[0]),
        wheel_z=np.array([wheel.pos[2], wheel.pos[0]]), arm_r=float(arm.size[0]),
        arm_half=float(arm.size[1]), cg=rp.cg_height, rest=rp.robot_height / 2.0,
        lever=rp.module_lever_arm, ceiling=rp.traction_normal_ceiling,
        up_floor=rp.traction_level_floor, up_full=rp.traction_upright_full,
        up_zero=rp.traction_upright_zero, tipped=rp.tipped_drag_mu, bump_mu=rp.bump_drag_mu,
        tilt_moi=float(model.body("robot0").inertia[0] / model.body("robot0").mass[0]), contact=table,
        ball_m=float(fuel.mass[0]), ball_i=float(fuel.inertia[0]),
        ball_damping=float(model.dof_damping[model.body_dofadr[fuel.id]]),
        reach=math.hypot(half[0], half[1]) + 0.02,
    )  # fmt: skip
