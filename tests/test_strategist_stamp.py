"""Recordings, runs and matches made with other sensors, or started otherwise, are not mixed."""

import json

import pytest

from pwrdrive.fsd import v4_files
from pwrdrive.strategist import heat, stamp, tracks


def told(fuel="map", field="rebuilt_2026_v2", gain=None):
    return stamp.make(fuel=fuel, sensing="real", field=field, sensors=heat.about(gain),
                      contact=tracks.about())  # fmt: skip


def refused(call, *args):
    with pytest.raises(SystemExit) as e:
        call(*args)
    assert e.value.code == 4


def test_a_stamp_tells_the_fuel_the_field_and_one_setting_from_another(monkeypatch):
    a = told()
    assert a == told() == json.loads(json.dumps(a))
    monkeypatch.setattr(heat, "PER_SHOT", 0.5)
    tags = {stamp.tag(s) for s in (a, told(), told("list"), told(field="rebuilt_2026"))}
    assert len(tags) == 4 and stamp.tag(a).startswith("map/real/rebuilt_2026_v2/")
    refused(stamp.check, told(), a, "this")
    refused(stamp.check, None, a, "this")
    stamp.check(a, a, "this")


def test_a_slower_ball_map_has_a_tag_of_its_own():
    assert told() == told(gain=0.5) and told()["sensors"]["gain"] == 0.5
    assert told(gain=0.25)["sensors"] == told()["sensors"] | {"gain": 0.25}
    assert stamp.tag(told(gain=0.25)) != stamp.tag(told())
    refused(stamp.check, told(), told(gain=0.25), "this")


def test_only_the_policy_of_v4_may_be_told_another_gain_and_only_that_of_v4_1(
    tmp_path, monkeypatch
):
    v4, other = tmp_path / "v4.npz", tmp_path / "other.npz"
    v4.write_bytes(b"v4")
    other.write_bytes(b"other")
    monkeypatch.setitem(v4_files.FILES, "policy.npz", v4_files.sha(v4))

    def check(here, policy, found=None):
        stamp.check(found or told(), v4_files.trained_with(here, policy), policy)

    for policy in (v4, other):
        check(told(), policy)
        for here in (told(gain=0.3), told("list"), told(field="rebuilt_2026")):
            refused(check, here, policy)
    check(told(gain=0.25), v4)
    refused(check, told(gain=0.25), other)
    refused(check, told("list", gain=0.25), v4)
    refused(check, told(field="rebuilt_2026", gain=0.25), v4)
    refused(check, told(gain=0.25), v4, told(gain=0.4))
    faster = told(gain=0.25)
    faster["sensors"]["fps"] = 30.0
    refused(check, faster, v4)


def test_a_folder_with_older_files_is_not_added_to(tmp_path):
    (tmp_path / "old").mkdir()
    (tmp_path / "old" / "1.npz").touch()
    refused(stamp.claim, tmp_path / "old", told(), "*.npz")
    stamp.claim(tmp_path / "new", told(), "*.npz")
    stamp.claim(tmp_path / "new", told(), "*.npz")
    assert stamp.read(tmp_path / "new") == told()
    refused(stamp.claim, tmp_path / "new", told("list"), "*.npz")


def row(**other):
    return dict(sensors="a", setup="real", start=stamp.START) | other


def test_rows_of_matches_have_to_agree():
    stamp.check_rows([row(), row()], "a", "real", "it")
    stamp.check_rows([row(start="before"), row(start="before")], None, None, "it")
    for other in (dict(sensors="b"), dict(setup="plain"), dict(start="before"),
                  dict(sensors=None)):  # fmt: skip
        refused(stamp.check_rows, [row(), row(**other)], None, None, "it")
        refused(stamp.check_rows, [row(**other)], "a", "real", "it")
