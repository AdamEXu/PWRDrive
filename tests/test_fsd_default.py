"""`--fsd` without a config in the real windowed loop: who drives, and that it turns itself on."""

import pytest
from cli_rig import free_port, run_app, ticks, until
from test_trigger import to_teleop

from pwrdrive.fsd.pilot import Pilot
from pwrdrive.fsd.v4_files import V4_FILES, usable

pytestmark = pytest.mark.build("box")
OFF = "strategist v4 is OFF: "


def played(*args, wait_for_teleop: bool):
    seen = {}

    def script(app):
        yield from ticks(3)
        switch = app.servers[-1].dash.driver
        seen["pilot"], seen["at once"] = type(switch.pilot), switch.engaged
        seen["alliance"] = app.sim.robot_alliance_names[switch.robot]
        if wait_for_teleop:
            yield from ticks(5)
            to_teleop(app.sim)
            yield from until(lambda: switch.engaged, "self-driving on")
        yield from ticks(20)
        seen["on"] = switch.engaged

    app = run_app(["run", "--fsd", "--dash", "--nt-port", free_port(), *args], script)
    assert app.code == 0 and seen["on"]
    return seen, app.text


@pytest.mark.skipif(not usable(V4_FILES), reason="the strategist's files are not here")
def test_v4_waits_out_auto_and_turns_itself_on():
    seen, text = played(wait_for_teleop=True)
    assert seen["pilot"] is not Pilot and not seen["at once"] and seen["alliance"] == "red"
    assert OFF not in text and "refused" not in text and text.count("self-driving ON") == 1


def test_without_the_files_the_planner_drives_at_once_after_one_line(tmp_path):
    seen, text = played("--strategist-files", tmp_path, wait_for_teleop=False)
    assert seen["pilot"] is Pilot and seen["at once"] and seen["alliance"] == "blue"
    (line,) = [ln for ln in text.splitlines() if "strategist" in ln]
    assert line.startswith(OFF) and str(tmp_path / "policy.npz") in line and "planner" in line


def test_the_planner_that_was_asked_for_drives_at_once_without_a_word_of_v4():
    seen, text = played("--strategist", "handwritten", wait_for_teleop=False)
    assert seen["pilot"] is Pilot and seen["at once"] and "strategist" not in text
