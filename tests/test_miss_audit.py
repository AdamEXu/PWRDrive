import numpy as np

from pwrdrive.learned_driving.eval_v5 import config
from pwrdrive.learned_driving.field import load_field
from pwrdrive.learned_driving.miss_audit import classify, lane_occupied, plant_time
from pwrdrive.learned_driving.route_eval import best_time

CFG = config("2026")
F = load_field(CFG.field_path, **CFG.field_options).arrays


def test_plant_limits_never_beat_the_constant_acceleration_best():
    pts = np.array([[2.0, 2.0], [6.0, 2.5], [8.0, 6.0]])
    best = best_time(F, pts, 4.0, 7.0, 0.0)
    assert plant_time(F, pts, 4.0, 7.0, 0.0, 2.0, 0.0) > best - 1e-6
    assert plant_time(F, pts, 4.0, 7.0, 1.5, 1.0, 0.0) > best


def test_a_robot_standing_in_the_route_lane_occupies_it():
    b = F.lane[0]
    xy = np.full((2, 10, 3, 2), 50.0)
    xy[0, :, 1] = [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]
    occupied = lane_occupied(F, xy, np.array([1, 1]), np.array([10, 10]))
    assert occupied.tolist() == [1.0, 0.0]


def test_classes_follow_the_oracle_then_the_wasted_seconds():
    f = {"near_last_share": 0.0, "covered_last": 0.0, "robot_close_last": 0.0,
         "all_but_yaw_last": 0.0, "pos_ok_last": 0.0, "slow_ok_last": 0.0}  # fmt: skip
    w = {"opponent within 0.3 m": 5.0, "moving without gain in the clear": 3.0}
    assert classify(f, w, "timeout", 20.0, 20.0, "traffic")[0] == "truly blocked"
    assert classify(f, w, "timeout", 20.0, 9.0, "traffic")[0] == "blocked unless squeezing"
    assert classify(f, w, "timeout", 4.0, 4.0, "traffic") == ("avoidably blocked",
                                                              "opponent within 0.3 m")  # fmt: skip
    w["moving without gain in the clear"] = 6.0
    assert classify(f, w, "timeout", 4.0, 4.0, "traffic")[0] == "driver stall or dither"
    assert classify(f, w, "timeout", 9.0, 9.0, "traffic")[0] == "time limit tight"
    assert classify(f, w, "structure", 4.0, 4.0, "traffic")[0] == "structure crash"
