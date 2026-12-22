import json

import numpy as np

from pwrdrive.learned_driving.human_data import inventory as inv


def zebra(red, blue, n=10):
    robots = {
        side: [{"team_key": f"frc{i}", "xs": xs, "ys": ys} for i, (xs, ys) in enumerate(tracks)]
        for side, tracks in (("red", red), ("blue", blue))
    }
    times = [round(i * 0.1, 1) for i in range(n)]
    return {"key": "2022aa_qm1", "times": times, "alliances": robots}


def moving(x0, n=10):
    return [x0 + 0.5 * i for i in range(n)], [5.0 + 0.1 * i for i in range(n)]


def test_gaps_become_nan_and_count_as_missing():
    xs, ys = moving(40)
    xs[2] = None
    row, points = inv.match_row(zebra([(xs, ys), ([None] * 10, [None] * 10)], [moving(5)]))
    assert (row["samples"], row["missing"], row["robots_with_data"]) == (30, 11, 2)
    assert len(points) == 19
    assert row["red_start_x"] == 40 and row["blue_start_x"] == 5
    assert row["jumps"] == row["frozen"] == row["outside"] == 0


def test_frozen_needs_half_a_second_of_identical_positions():
    times = np.arange(12) * 0.1
    track = np.c_[np.arange(12.0), np.zeros(12)]
    track[2:7] = track[2]
    assert not inv.frozen_mask(times, track).any()
    track[2:8] = track[2]
    assert np.flatnonzero(inv.frozen_mask(times, track)).tolist() == [2, 3, 4, 5, 6, 7]


def test_gaps_are_not_frozen():
    assert not inv.frozen_mask(np.arange(12) * 0.1, np.full((12, 2), np.nan)).any()


def test_jumps_ignore_steps_across_gaps():
    track = np.zeros((6, 2))
    track[2] = np.nan
    track[3:] = 20
    assert inv.jump_count(np.arange(6) * 0.1, track) == (0, 3)
    track[5] = 25
    assert inv.jump_count(np.arange(6) * 0.1, track) == (1, 3)


def test_build_reads_the_download_layout(tmp_path):
    (tmp_path / "metadata").mkdir()
    (tmp_path / "zebra/2022aa").mkdir(parents=True)
    meta = {"key": "2022aa_qm1", "event_key": "2022aa", "event_name": "A", "comp_level": "qm"}
    (tmp_path / "metadata/2022.jsonl").write_text(json.dumps(meta) + "\n")
    data = zebra([moving(x) for x in (40, 41, 42)], [moving(x) for x in (5, 6, 60)])
    (tmp_path / "zebra/2022aa/2022aa_qm1.json").write_text(json.dumps(data))
    report, rows = inv.build(tmp_path, [2022])
    season = report["seasons"][2022]
    assert (season["events"], season["matches"], season["all_six_robots"]) == (1, 1, 1)
    assert season["outside_field_fraction"] == round(10 / 60, 5)
    assert season["matches_red_starts_at_high_x"] == 1
    assert season["matches_with_narrow_x_span"] == 0
    assert rows[0]["event"] == "2022aa"
