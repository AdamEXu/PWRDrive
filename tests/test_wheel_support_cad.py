"""The CAD meshes are pictures: they must not change what the wheels stand on."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from pwrdrive.app.cli import _try_build_visual
from pwrdrive.config import load_config
from pwrdrive.core.sim import Controls, Sim

CONFIG = "configs/battleroom.toml"


@pytest.fixture(scope="module")
def sims():
    config = load_config(CONFIG)
    visual = _try_build_visual(config)
    if visual is None:
        pytest.skip("converted OBJ build cache absent (run pwrdrive.assets.pipeline)")
    return Sim(config, visual=visual), Sim(config)


def test_wheels_feel_the_field_and_not_the_drawn_robot(sims):
    drawn, plain = sims
    for s in sims:
        s.reset(0)
    robots = drawn._fuel._qpos0
    assert robots > plain._fuel._qpos0, "no visual joints: the drawn sim has no CAD"
    c = Controls.zeros(6)
    rng = np.random.default_rng(0)
    seen = []
    for k in range(200):
        if k % 20 == 0:
            c.chassis[:] = rng.uniform(-3.5, 3.5, (6, 3))
        drawn.step(c)
        for a, b in zip(drawn._qpos_adr, plain._qpos_adr, strict=True):
            plain._data.qpos[b : b + 7] = drawn._data.qpos[a : a + 7]
        plain._data.qpos[plain._fuel._qpos0 :] = drawn._data.qpos[robots:]
        for s in sims:
            mujoco.mj_kinematics(s._model, s._data)
            s._drivetrain._sample_wheel_support(s._data)
        want = plain._drivetrain.wheel_support().copy()
        assert np.array_equal(drawn._drivetrain.wheel_support(), want), k
        seen.append(want)
    assert np.min(seen) == 0.0 and np.max(seen) == 1.0


def test_compiled_wheel_support_is_the_reference_with_cad(sims, monkeypatch):
    drawn = sims[0]
    python_substeps = []
    real = drawn._intake.apply_substep
    monkeypatch.setattr(
        drawn._intake, "apply_substep", lambda *a: (python_substeps.append(1), real(*a))
    )
    c = Controls.zeros(6)
    c.chassis[:] = (2.0, 1.0, 1.0)
    runs = []
    for compiled in (True, False):
        drawn.reset(1)
        assert drawn._fast is not None
        if not compiled:
            drawn._fast = None
        python_substeps.clear()
        support = []
        for _ in range(60):
            drawn.step(c)
            support.append(drawn._drivetrain.wheel_support().copy())
        assert len(python_substeps) == (0 if compiled else 60 * drawn._substeps)
        runs.append(np.array(support))
    np.testing.assert_allclose(runs[0], runs[1], rtol=0, atol=1e-6)
    assert runs[0].min() < 1.0
