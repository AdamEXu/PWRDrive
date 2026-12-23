"""The corrected 2026 field against the official sizes in `pwrdrive.official_field`."""

from __future__ import annotations

import subprocess
import sys

import pytest
from field_rows import Probe, rows

from pwrdrive.dash_sim import field_2026

BUILT = rows(Probe())


@pytest.mark.parametrize("name, official, built, source", BUILT, ids=[r[0] for r in BUILT])
def test_the_model_has_the_official_size(name, official, built, source):
    near = 0.5 if "degrees" in name else 0.01
    assert built == pytest.approx(official, abs=near), f"{name} ({source})"


def test_the_plan_map_is_up_to_date():
    done = subprocess.run([sys.executable, "-m", "pwrdrive.dash_sim.field_2026", "--check"])
    assert done.returncode == 0
    assert field_2026.PLAN.name == "rebuilt_2026_v2_plan.toml"
