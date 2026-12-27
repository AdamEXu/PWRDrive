"""The corrected 2026 field against the official sizes in `pwrdrive.official_field`."""

from __future__ import annotations

import json
import subprocess
import sys
import tomllib

import pytest
from field_rows import Probe, rows

from pwrdrive import official_field as of
from pwrdrive.dash_sim import field_2026
from pwrdrive.sim2d import match_field

PROBE = Probe()
BUILT = rows(PROBE)
ARMS = [
    (tag, size.m)
    for kind, size in (("fixed", of.FIXED_ARM), ("hinged", of.HINGED_ARM))
    for tag in of.TRENCH_TAGS[kind]
]


@pytest.mark.parametrize("name, official, built, source", BUILT, ids=[r[0] for r in BUILT])
def test_the_model_has_the_official_size(name, official, built, source):
    near = 0.5 if "degrees" in name else 0.01
    assert built == pytest.approx(official, abs=near), f"{name} ({source})"


@pytest.fixture(scope="module")
def tags():
    layout = field_2026.SOURCE.with_name("2026-rebuilt-welded.json")
    at = ((t["ID"], t["pose"]["translation"]) for t in json.loads(layout.read_text())["tags"])
    return {i: (p["x"], p["y"]) for i, p in at}


@pytest.mark.parametrize("tag, depth", ARMS, ids=[str(a[0]) for a in ARMS])
def test_each_tag_stands_on_the_arm_the_cad_fixes_it_to(tags, tag, depth):
    x, y = tags[tag]
    middle = of.HUB_X.m if x < of.LENGTH.m / 2 else of.LENGTH.m - of.HUB_X.m
    under_it = lambda a: PROBE.ray((a, y, 0.1), (0, 0, 1)) < 1.0  # noqa: E731
    in_mujoco = PROBE.span(under_it, middle - 1, middle + 1)
    s = match_field.scene(PROBE.model)
    over = (s.low <= (middle, y, 0.6)).all(1) & (s.high >= (middle, y, 0.6)).all(1)
    plan = tomllib.loads(field_2026.PLAN.read_text())
    roofs = [r for p in plan["passages"] for r in p["roofs"]]
    on_the_map = [x1 - x0 for x0, y0, x1, y1 in roofs if x0 < middle < x1 and y0 < y < y1]
    assert in_mujoco == pytest.approx(depth, abs=0.002)
    assert (s.high - s.low)[over, 0].tolist() == pytest.approx([depth], abs=0.001)
    assert on_the_map == pytest.approx([depth], abs=0.001)


def test_the_plan_map_is_up_to_date():
    done = subprocess.run([sys.executable, "-m", "pwrdrive.dash_sim.field_2026", "--check"])
    assert done.returncode == 0
    assert field_2026.PLAN.name == "rebuilt_2026_v2_plan.toml"
