"""Settings of the human-like robots (`human_kernel`): everything fitted or guessed is here or in
a game file under human_play/.

A game file names a simulator field, says where robots score, collect, climb and start, states the
rules for defending, and may change habits that depend on the game. Nothing else knows about
seasons, so a new game needs one new file. Places are boxes for the blue alliance; red's are
mirrored or turned to match. Rules are facts from the manual and are never tuned.

`PROFILES` holds measured robot-matches of the fitting events: top speed, acceleration, braking,
stop length and its spread, and whether the robot fetched game pieces from across the field. A
simulated robot draws one row of its skill level, which keeps the
real spread and the real link between, say, speed and acceleration.

Fields of `HumanConfig` marked GUESS have no measurement behind them and are ranges drawn per
robot. The others were tuned until simulated matches measured like real ones (`human_fit tune`):
how people drive is in human_play/people.toml, the same for every game, and what depends on the
game is under [habits] in its file.
"""

from __future__ import annotations

import json
import tomllib
from dataclasses import dataclass, fields
from functools import cache
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .config import EnvConfig, Pair
from .field import OTHER_BUMP_MPS, FieldMap, _ccw, _half_planes, _intersect, load_field

PLAY = Path(__file__).with_name("human_play")
PROFILES = PLAY / "profiles.json"
PEOPLE = PLAY / "people.toml"
LEVELS = ("low", "middle", "high")
KINDS = ("score", "pickup", "climb", "start")
WHO = ("target", "visitor", "either")  # must be in a zone for contact to be a foul
ZONE_SIDES = 8
ALL_MATCH = 900.0  # s
WALL_GAP = 0.1  # m; a zone's side this close to the field's edge lies on it
PROFILE_COLUMNS = ("speed_p95", "accel_p95", "brake_p95", "stop_median", "stop_p90", "crosses")
# The flat [scoring] array the kernels read. Pairs are (low, high) per robot, triples by level.
SCORING = (
    ("on", 1), ("shoot", 1), ("settle", 2), ("slow", 1), ("off", 1), ("switch", 2),
    ("press_room", 1), ("points", 3), ("capacity", 3), ("fire", 3), ("hub_end", 1),
    ("hub_s", 1), ("hub_shifts", 1),
)  # fmt: skip
SCORING_AT = dict(
    zip(
        (n for n, _ in SCORING), np.cumsum([0, *(k for _, k in SCORING)])[:-1].tolist(), strict=True
    )
)
SCORING_SIZE = sum(k for _, k in SCORING)


@dataclass(frozen=True, slots=True)
class HumanConfig:
    """Pairs are (low, high), drawn per robot and match unless noted."""

    # From measured to commanded values.
    speed_gain: float = 1.12
    accel_gain: float = 1.25
    brake_gain: float = 1.25
    side_gain: float = 1.4  # how much harder it changes direction than it brakes
    dwell_gain: float = 0.9

    # Trips. A leg is the way from a pickup place to a scoring place or back.
    effort: Pair = (0.4, 0.8)  # least share of its top speed on a trip; each draws from here to 1
    flat_out: float = 8.0  # m; on trips this long it uses all of its speed
    errand: Pair = (0.05, 0.5)  # chance that a leg is not direct
    direct: float = 0.4  # the same chance for robots that cross the field, as a share of it
    detours: Pair = (0.3, 1.8)  # points visited on such a leg beyond the first, on average
    detour_spread: Pair = (0.6, 1.8)  # m that they lie off the way
    hesitate: Pair = (0.3, 0.8)  # share of those points at which it stops
    short_stop: float = 0.6  # length of such a stop, as a share of its usual one
    pickup_stop: float = 0.8  # length of a stop at a pickup place over one at a scoring place
    again: Pair = (0.1, 0.5)  # chance of a second spot at the same place
    shuffle: Pair = (0.1, 0.7)  # chance, every time it looks up during a stop, of creeping a bit
    creep: float = 0.8  # m/s at most while doing so
    pass_through: float = 0.12  # share of places left without stopping
    loyalty: Pair = (0.3, 0.9)  # share of visits to its favourite spot
    near: float = 20.0  # m; how quickly a spot loses appeal with distance
    lane: Pair = (0.0, 1.0)  # m to one side of the straight way, standard deviation over trips
    berth: Pair = (0.0, 0.5)  # m of extra room around the corners of structures
    late_brake: Pair = (0.6, 0.9)  # share of its usual braking that it plans a stop with
    wobble: Pair = (0.05, 0.25)  # rad, standard deviation of the aiming error
    wobble_s: float = 1.0  # how long an aiming error lasts
    dead: float = 0.01  # share of robots that break down during the match

    # Other robots.
    room_team: Pair = (1.2, 1.9)  # m between centres that it wants to keep
    room_opponent: Pair = (0.9, 1.6)
    headway: float = 0.3  # s; that room grows by so much when it closes in on them
    notice_team: Pair = (0.6, 1.0)  # share of the time it has a robot in mind
    notice_opponent: Pair = (0.4, 0.9)
    care: Pair = (1.0, 3.0)  # what keeping that room is worth against a straight way
    bend_cost: float = 0.9  # what leaving the straight way costs
    wait_cost: float = 0.5  # what going at half speed costs
    horizon: Pair = (1.2, 2.0)  # s it looks ahead
    push_on: Pair = (0.3, 0.9)  # chance of driving on against an opponent that touches it

    # Defence.
    defenders: tuple[float, float, float] = (0.25, 0.15, 0.06)  # share by level
    keen: Pair = (0.3, 0.8)  # chance that a defender defends after a visit to a place
    casual: float = 0.01  # the same chance for everybody else
    defend_s: float = 8.0  # median of how long it stays with a robot
    defend_spread: float = 0.7  # standard deviation of that length's logarithm
    defend_gap: Pair = (0.95, 1.25)  # m between centres that it aims for
    defend_angle: Pair = (0.0, 1.6)  # rad between its place and its target's way

    # GUESS: what tracks without heading or driver inputs cannot show.
    reaction: Pair = (0.15, 0.35)  # s from seeing to moving the stick
    look: Pair = (0.2, 0.5)  # s between decisions; each is drawn from the robot's range
    judge_pos: float = 0.10  # m, error in where others are
    judge_vel: float = 0.25  # m/s
    misjudge: Pair = (0.8, 1.15)  # per trip: braking distance as judged over the real one
    patience: Pair = (1.0, 4.0)  # s before giving up on a spot that is taken
    stuck_s: Pair = (0.8, 2.0)  # s without progress before trying something else
    pin_patience: Pair = (0.25, 0.6)  # share of the allowed time before it lets a robot go
    obey: Pair = (0.92, 1.0)  # share of its defences in which it keeps to the game's rules
    zone_margin: float = 0.5  # m that it keeps from lines it must not cross
    turns: float = 0.5  # chance per trip of turning the chassis to a new heading
    turn_speed: Pair = (1.5, 4.0)  # rad/s


class Rules(NamedTuple):
    """What a game forbids defenders; flat numbers that the kernels read too."""

    pin: np.ndarray  # seconds, metres apart, seconds to wait; robots allowed beyond x; x
    # (Z, 4 + 3 * ZONE_SIDES): who (`WHO`), seconds left from and to, sides, then for every side
    # nx, ny, offset with the inside at n.p <= offset, for zones of the blue alliance
    zones: np.ndarray
    names: tuple[str, ...]
    barred: tuple[np.ndarray, ...]  # zones that visitors have to stay out of,
    always: int  # this many of them all match long
    late: float  # and the rest in this many last seconds


def _rules(raw: dict, bound: np.ndarray) -> Rules:
    zones = np.zeros((len(raw.get("zones", ())), 4 + 3 * ZONE_SIDES))
    for row, z in zip(zones, raw.get("zones", ()), strict=True):
        shape = _ccw(np.array(z["shape"], float))
        sides = _half_planes(shape)
        beyond = (shape + np.roll(shape, -1, 0)) / 2 + WALL_GAP * sides[:, :2]
        # A field wall is no way out of a zone.
        sides[(beyond @ bound[:, :2].T > bound[:, 2]).any(1), 2] += 100.0
        row[:4] = WHO.index(z["who"]), *z["left"], len(sides)
        row[4 : 4 + 3 * len(sides)] = sides.ravel()
    pin = [raw["pin_seconds"], raw["pin_distance"], raw["pin_wait"],
           raw.get("beyond_limit", 99), raw.get("beyond_x", 0.0)]  # fmt: skip
    closed = [z for z in raw.get("zones", ()) if z["who"] != "target"]
    always = [z for z in closed if z["left"][0] <= 0.0 and z["left"][1] >= ALL_MATCH]
    late = [z for z in closed if z not in always]
    if any(z["left"][0] > 0.0 for z in late) or len({z["left"][1] for z in late}) > 1:
        raise ValueError("zones that close to visitors must all do so at one time, until the end")
    barred = tuple(np.array(z["shape"], float) for z in (*always, *late))
    names = tuple(z["name"] for z in raw.get("zones", ()))
    closing = late[0]["left"][1] if late else 0.0
    return Rules(np.array(pin, float), zones, names, barred, len(always), closing)


def _widened(field: FieldMap, shape: np.ndarray, margin: float) -> np.ndarray:
    """A zone grown by `margin`, except where a wall or structure already closes it off."""
    shape, a = _ccw(shape), field.arrays
    sides = _half_planes(shape)
    for side, at in zip(sides, (shape + np.roll(shape, -1, 0)) / 2, strict=True):
        x, y = at + 0.05 * side[:2]
        closed = (a.bound[:, :2] @ (x, y) > a.bound[:, 2]).any() or any(
            (h[:n, :2] @ (x, y) < h[:n, 2]).all() for h, n in zip(a.poly_h, a.poly_n, strict=True)
        )
        side[2] += 0.0 if closed else margin
    return np.array([_intersect(sides[i - 1], sides[i]) for i in range(len(sides))])


# Human-like robots cross bumps. Those that fit under the trenches drive through them on lanes
# that the largest of them fits; the others keep out of them.
OTHER_HALF = EnvConfig().other_half_size[1]
HUMAN_ROUTING = {"half": OTHER_HALF, "bump_mps": OTHER_BUMP_MPS}
NO_TRENCH = {"half": None, "bump_mps": OTHER_BUMP_MPS}


def _ways(field_path: Path, field: FieldMap, radius: float, mirrored: bool, rules: Rules,
          margin: float) -> Ways:  # fmt: skip
    """Blue's ways go around red's zones and the other way round; on a field with trenches, the
    same again through their lanes."""
    barred = [_widened(field, shape, margin) for shape in rules.barred]
    size = np.array([field.arrays.length, field.arrays.width])
    lane = field.arrays.lane
    routings = (NO_TRENCH, HUMAN_ROUTING) if lane.shape[0] else (NO_TRENCH,)
    out = []
    for routing, team, count in (
        (r, team, count)
        for r in routings
        for team, count in ((0, rules.always), (1, rules.always), (0, 0), (0, None), (1, None))
    ):
        shapes = []
        for shape in barred[:count]:
            if team == 0:
                shape = np.stack(
                    (size[0] - shape[:, 0], shape[:, 1] if mirrored else size[1] - shape[:, 1]), -1
                )
            shapes.append(shape)
        # Every variant needs the same number of obstacles; a far away one blocks nothing.
        shapes += [shape - 99.0 for shape in barred[len(shapes) :]]
        a = load_field(field_path, route_radius=radius, extra=shapes, **routing).arrays
        out.append((a.grown_h, a.grown_n, a.nav, a.nav_d))
    most = max(len(nav) for _, _, nav, _ in out)
    nodes, between = np.zeros((len(out), most, 2)), np.full((len(out), most, most), 1e9)
    for k, (_, _, nav, apart) in enumerate(out):
        # Unused rows repeat the last node, which changes no route.
        pick = np.minimum(np.arange(most), len(nav) - 1)
        nodes[k], between[k] = nav[pick], apart[np.ix_(pick, pick)]
    grown_h, grown_n = (np.stack([o[k] for o in out]) for k in (0, 1))
    return Ways(grown_h, grown_n, nodes, between, radius, rules.late, lane)


class Ways(NamedTuple):
    """`FieldArrays`' routing members for a robot that keeps out of the opponents' zones: blue,
    red, one that does not care, and blue and red again in the `late` last seconds; then, if the
    field has trench lanes, those five through them. The zones are lines on the carpet: nothing
    stops a robot from crossing them."""

    grown_h: np.ndarray
    grown_n: np.ndarray
    nav: np.ndarray
    nav_d: np.ndarray
    radius: float
    late: float
    lane: np.ndarray  # (L, 9) `FieldArrays.lane` for robots of OTHER_HALF


class Scoring(NamedTuple):
    """How a game pays for a visit to a `score` place, from its [scoring] table; see `scoring`."""

    values: np.ndarray  # SCORING, with `on` 0
    place_points: np.ndarray  # (P,) share of a robot's points that each place is worth
    passages: tuple[tuple[str, str, np.ndarray], ...]  # name, pair, box for blue
    fouls: tuple[float, float]  # points to the opponents for a minor and a major foul


def _scoring(raw: dict) -> Scoring:
    table = raw.get("scoring", {})
    values = np.zeros(SCORING_SIZE)
    given = {"on": 0.0, "shoot": float(table.get("shoot", False))} | {
        k: v for k, v in table.items() if k != "shoot"
    }
    for name, size in SCORING:
        if name in given:
            values[SCORING_AT[name] : SCORING_AT[name] + size] = given[name]
    points = np.array([p.get("points", 1.0) for p in raw["places"]], float)
    passages = tuple(
        (q["name"], q["pair"], np.array(q["box"], float)) for q in raw.get("passages", ())
    )
    return Scoring(values, points, passages, tuple(table.get("fouls", (0.0, 0.0))))


class Game(NamedTuple):
    name: str
    field_path: Path
    field: FieldMap
    mirrored: bool
    teleop: tuple[float, float]
    places: np.ndarray  # (P, 7): kind, x0, y0, x1, y1, weight, weight for locals
    seasons: tuple[int, ...]  # whose profiles its robots draw from
    habits: HumanConfig
    rules: Rules
    ways: Ways
    scoring: Scoring


@cache
def game(name: str | Path) -> Game:
    """`name` is a file in human_play/ without its ending, or a path to one."""
    path = Path(name)
    if path.suffix != ".toml":
        path = PLAY / f"{name}.toml"
    raw = tomllib.loads(path.read_text())
    field_path = (path.parent / raw["field"]).resolve()
    places = np.array(
        [(KINDS.index(p["kind"]), *p["box"], p["weight"], p["local"]) for p in raw["places"]], float
    )
    for kind in ("score", "pickup", "start"):
        if not (places[:, 0] == KINDS.index(kind)).any():
            raise ValueError(f"{path} names no {kind} place")
    tuned = tomllib.loads(PEOPLE.read_text()) | raw.get("habits", {})
    habits = HumanConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in tuned.items()})
    field = load_field(field_path, route_radius=raw["route_radius"], **HUMAN_ROUTING)
    rules = _rules(raw["rules"], field.arrays.bound)
    return Game(
        raw["name"],
        field_path,
        field,
        raw["mirrored"],
        tuple(raw["teleop"]),
        places,
        tuple(raw["profiles"]),
        habits,
        rules,
        _ways(
            field_path,
            field,
            raw["route_radius"],
            raw["mirrored"],
            rules,
            habits.zone_margin,
        ),
        _scoring(raw),
    )


_WIDTH = {f.name: np.size(getattr(HumanConfig(), f.name)) for f in fields(HumanConfig)}
# Where each setting starts in the flat array that the kernels read.
AT = dict(zip(_WIDTH, np.cumsum([0, *_WIDTH.values()])[:-1].tolist(), strict=True))


def flat(cfg: HumanConfig) -> np.ndarray:
    return np.concatenate([np.atleast_1d(getattr(cfg, name)) for name in _WIDTH]).astype(float)


def profile_table(seasons: tuple[int, ...], path: Path = PROFILES) -> np.ndarray:
    """(level, row, column) with the same number of rows for every level."""
    stored = json.loads(path.read_text())
    by_level = [np.concatenate([stored[str(y)][k] for y in seasons]) for k in LEVELS]
    count = max(len(rows) for rows in by_level)
    return np.stack([rows[np.arange(count) * len(rows) // count] for rows in by_level])


class HumanArrays(NamedTuple):
    habits: np.ndarray
    places: np.ndarray
    profiles: np.ndarray
    itineraries: np.ndarray  # (robot-match, node, 4): x, y, seconds there (0 passes), blue's view
    mirrored: float
    pin_rule: np.ndarray
    zones: np.ndarray
    grown_h: np.ndarray
    grown_n: np.ndarray
    nav: np.ndarray
    nav_d: np.ndarray
    radius: float
    late: float
    lane: np.ndarray
    scoring: np.ndarray
    place_points: np.ndarray


NO_ITINERARIES = np.zeros((0, 1, 3))


def scoring(g: Game, on: bool = True) -> np.ndarray:
    """The game's [scoring] for the kernels. Off, robots play exactly as before it existed."""
    if on and not g.scoring.values[SCORING_AT["points"]]:
        raise ValueError(f"{g.name} has no [scoring] table")
    values = g.scoring.values.copy()
    values[SCORING_AT["on"]] = float(on)
    return values


def human_arrays(
    g: Game,
    habits: HumanConfig | None = None,
    itineraries: np.ndarray = NO_ITINERARIES,
    scored: bool = False,
) -> HumanArrays:
    return HumanArrays(
        flat(habits or g.habits),
        g.places,
        profile_table(g.seasons),
        itineraries,
        float(g.mirrored),
        g.rules.pin,
        g.rules.zones,
        *g.ways,
        scoring(g, scored) if scored else np.zeros(SCORING_SIZE),
        g.scoring.place_points,
    )


NO_HUMANS = HumanArrays(
    flat(HumanConfig()), np.zeros((0, 7)), np.zeros((3, 1, 6)), NO_ITINERARIES, 1.0,
    np.zeros(5), np.zeros((0, 4 + 3 * ZONE_SIDES)), np.zeros((3, 0, 1, 3)),
    np.zeros((3, 0), np.int64), np.zeros((3, 0, 2)), np.zeros((3, 0, 0)), 0.5, 0.0,
    np.zeros((0, 9)), np.zeros(SCORING_SIZE), np.zeros(0),
)  # fmt: skip
