"""What a driver, a policy or a viewer could notice of balls, mechanisms and rules: where MuJoCo
does it, which scenarios measure it, and what the 2D simulator had of it at SIM2D."""

from __future__ import annotations

import ast
from functools import cache
from pathlib import Path
from typing import NamedTuple

PACKAGE = Path(__file__).parents[1]
SIM2D = "9b7bbef"  # feat/sim2d-from-mujoco
MISSING = "missing"


class Entry(NamedTuple):
    what: str
    where: str  # "file.py:Name.name", with commas
    measured: str  # parts of behaviours' names, with commas; "-" and a reason if none does
    sim2d: str = MISSING


CATALOGUE = {
    "Balls on the field": [
        Entry(
            "roll and slow down",
            "config/models.py:FuelConfig.linear_damping, core/model.py:build_model",
            "ball rolling",
        ),
        Entry(
            "bounce off walls, hubs, towers and robots",
            "config/models.py:FuelConfig.restitution, core/model.py:build_mjcf",
            "ball against a wall",
        ),
        Entry("drop and bounce", "core/model.py:build_mjcf", "ball falling"),
        Entry("hit one another", "core/model.py:build_mjcf", "ball hitting a ball"),
        Entry("roll up, over and back off a bump", "core/model.py:_build_bumps", "onto a bump"),
        Entry("get over a depot's curb", "core/model.py:_build_depots", "into a depot"),
        Entry("lie in heaps and slide apart", "core/model.py:build_mjcf", "heap falling apart"),
        Entry(
            "are pushed, spread and thrown up by a bumper, and slow the robot",
            "core/model.py:build_mjcf",
            "pushing a pile, pushing one ball",
        ),
        Entry("get stuck between robot and wall", "core/model.py:build_mjcf", "between a robot"),
        Entry(
            "leave the field and go to a human player",
            "core/fuel.py:FuelSystem.recover_out_of_bounds",
            "ball leaving",
        ),
        Entry(
            "start in the depots, at the human players, in the middle and aboard",
            "core/fuel.py:FuelSystem.reset",
            "first minute",
        ),
    ],
    "Intake and way through the robot": [
        Entry(
            "a ball is taken in, or not, by speed, angle and offset",
            "core/intake.py:IntakeSystem.approach_rates, core/intake.py:IntakeSystem.tick",
            "taking in one ball, how soon another robot",
        ),
        Entry(
            "a ball that is not taken bounces off the roller",
            "core/intake.py:IntakeSystem._bounce_off",
            "taking in one ball",
        ),
        Entry(
            "another robot is full at three balls",
            "core/intake.py:IntakeSystem._has_room",
            "filling up",
        ),
        Entry(
            "time through the robot, balls a second",
            "core/intake.py:IntakeSystem._advance_queue",
            "way through",
        ),
        Entry(
            "balls stick, and a later one shoves them free",
            "core/intake.py:IntakeSystem._capture_into_path, "
            "core/intake.py:IntakeSystem._resolve_shove",
            "way through, taking in one ball",
        ),
        Entry(
            "balls are spat out",
            "core/intake.py:IntakeSystem._eject_mouth_ball",
            "spitting",
        ),
        Entry(
            "collecting and shooting at once",
            "core/intake.py:IntakeSystem._collect_fire_requests",
            "collecting and shooting",
        ),
        Entry(
            "the arm takes its time",
            "dynamics/wrist.py:step",
            "arm moving",
            "only in the older Sim2D; the new physics keeps the arm in one place",
        ),
    ],
    "Shooter": [
        Entry(
            "wheels idle at 1500 rpm and speed up when a ball is aboard",
            "core/shooter.py:ShooterSystem._advance_flywheel",
            "standstill, in a row",
        ),
        Entry(
            "the turret turns to the hub, and lags when the robot turns",
            "core/shooter.py:ShooterSystem._advance_turret",
            "standstill, while turning",
        ),
        Entry(
            "a ball waits until wheels and turret are ready",
            "core/shooter.py:ShooterSystem.spun_up, core/shooter.py:ShooterSystem.aim_ready",
            "standstill, while driving, while turning",
        ),
        Entry(
            "each ball slows the wheels, so shots in a row are spaced and spread",
            "core/shooter.py:ShooterSystem.on_shot",
            "in a row",
        ),
        Entry(
            "speed, arc, flight time and accuracy by distance",
            "core/ballistics.py:muzzle_speed, core/ballistics.py:opening_pass",
            "standstill, too far",
        ),
        Entry(
            "shots on the move are led, and carry the robot's speed",
            "core/ballistics.py:lead_compensate, core/shooting.py:ShootingSystem._fire_request",
            "while driving",
        ),
        Entry(
            "misses hit the hub or land, bounce and roll on",
            "core/shooting.py:ShootingSystem._advance_flights",
            "standstill, too far",
        ),
        Entry(
            "passes to a point (feat/mujoco-fsd-rules only)",
            "core/shooting.py:ShootingSystem._aim_inputs",
            "pass to a point",
        ),
    ],
    "Hub, clock and points": [
        Entry(
            "a ball in the hub comes back out on the side of the middle",
            "core/shooting.py:ShootingSystem._recirculate",
            "hub giving",
        ),
        Entry(
            "human players roll balls in while a robot of theirs is near",
            "core/sim.py:Sim._chute_policy, core/fuel.py:FuelSystem.release_chute",
            "human player",
        ),
        Entry("clock and periods", "core/match.py:resolve_period", "clock"),
        Entry(
            "hubs go on and off by who led after AUTO",
            "core/match.py:MatchFSM._latch_game_data, "
            "core/match.py:MatchFSM._hub_inactive_alliance",
            "clock",
        ),
        Entry(
            "a ball counts one point, and for 3 s after the hub goes off",
            "core/match.py:MatchFSM.register_fuel_arrival, core/scoring.py:ScoreState.add_fuel",
            "clock",
        ),
        Entry(
            "shots from outside the zone do not count",
            "core/shooting.py:ShootingSystem._bumper_in_alliance_zone",
            "- only that they bring no points and no foul (fouls)",
        ),
        Entry("crossing the middle in AUTO: 15 points", "core/sim.py:Sim._check_g403", "fouls"),
        Entry(
            "robots are off before the match and driven ones after it",
            "core/sim.py:Sim._gate_controls",
            "- not measured by itself; whole matches start from it",
        ),
        Entry(
            "climbing and tower points",
            "core/scoring.py:ScoreState.register_tower",
            "- nothing in MuJoCo calls it",
        ),
    ],
    "The robot": [
        Entry(
            "tilts and lifts off on a bump",
            "core/model.py:_build_bumps",
            "tilt over a bump",
            "missing; tip_margin is a number for policies, nothing moves",
        ),
        Entry("hardly tilts when rammed", "core/model.py:_add_robot", "tilt when rammed"),
        Entry(
            "damage to the intake from walls and robots",
            "core/sim.py:Sim._grade_contact",
            "damage to the intake",
        ),
        Entry(
            "damage to the intake from bumps",
            "core/sim.py:Sim._jack_severity",
            "damage to the intake",
        ),
        Entry(
            "a raised arm under a trench stops the robot dead and breaks",
            "core/sim.py:Sim._check_trench_strike",
            "damage to the intake",
            "wrong: the older Sim2D sets a flag and lets it drive on; the new physics has none",
        ),
        Entry(
            "a broken intake still works",
            "core/sim.py:Sim._accumulate_intake_damage",
            "- read in the code: nothing uses the damage",
        ),
    ],
    "Other robots": [
        Entry(
            "scripted robots fetch, shoot, get stuck and collide",
            "control/scripted.py:ScriptedSource.poll",
            "first minute, whole match",
            "different: its human-like drivers are another kind, without balls",
        ),
        Entry(
            "their AUTO routine",
            "control/scripted.py:AutonShootSource.poll",
            "first minute",
        ),
        Entry(
            "our robot, self-driving, through a match",
            "fsd/pilot.py:Pilot",
            "whole match",
            "drives single trips; no balls, clock or score",
        ),
    ],
}


@cache
def _lines(file: str) -> dict[str, int]:
    out = {}

    def walk(body, prefix):
        for node in body:
            names = [getattr(node, "name", None)]
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                names = [node.target.id]
            for name in filter(None, names):
                out[prefix + name] = node.lineno
                if isinstance(node, ast.ClassDef):
                    walk(node.body, f"{name}.")

    walk(ast.parse((PACKAGE / file).read_text()).body, "")
    return out


def line(where: str) -> str:
    file, name = where.strip().split(":")
    return f"pwrdrive/{file}:{_lines(file)[name]}"


def text() -> str:
    out = []
    for part, rows in CATALOGUE.items():
        out.append(part)
        for e in rows:
            places = ", ".join(line(w) for w in e.where.split(","))
            out += [f"  {e.what}", f"      MuJoCo    {places}", f"      measured  {e.measured}",
                    f"      2D        {e.sim2d}"]  # fmt: skip
    return "\n".join([*out, f"2D as of {SIM2D}, feat/sim2d-from-mujoco"])
