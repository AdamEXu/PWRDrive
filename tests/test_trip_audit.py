import math

import numpy as np
import pytest

from pwrdrive.config.models import RobotParams
from pwrdrive.learned_driving.trip_audit import fastest

RP = RobotParams()
PLANT = np.array([RP.drive_tau, RP.drive_gain, RP.accel_a0, RP.accel_droop, RP.steer_k, 1.0,
                  RP.mass, RP.moi])  # fmt: skip


def test_the_fastest_trip_cruises_at_top_speed_between_speeding_up_and_braking():
    top = RP.drive_gain * 4.0
    long, short = fastest(12.0, 4.0, PLANT, 0.0, 6.0), fastest(1.0, 4.0, PLANT, 0.0, 6.0)
    assert 12.0 / top < long < 12.0 / top + 2.0
    assert short > 1.0 / top
    assert fastest(24.0, 4.0, PLANT, 0.0, 6.0) - long == pytest.approx(12.0 / top, rel=0.02)


def test_turning_bounds_a_short_trip():
    assert fastest(0.05, 4.0, PLANT, math.pi, 2.0) == math.pi / 2.0
