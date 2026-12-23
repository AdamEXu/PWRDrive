"""How balls, mechanisms and matches behave in MuJoCo, as a test any simulator can take.

`python -m pwrdrive.simref --help` lists the commands. To test another simulator, write a class
with the two methods of `api.Simulator` and name it as `package.module:Class`."""

from .api import Command, Frame, Recording, Simulator, run
from .scenario import Robot, Scenario

__all__ = ["Command", "Frame", "Recording", "Robot", "Scenario", "Simulator", "run"]
