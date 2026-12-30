"""Whole matches of a policy beside the hand-written strategy, and what may be compared in them."""

import json
import subprocess
from concurrent.futures import BrokenExecutor, Future
from types import SimpleNamespace

import numpy as np
import pytest

from pwrdrive.fsd import v4_files
from pwrdrive.fuel_map import fast
from pwrdrive.learned_driving.arena_policy import EGO_SIZE, ENTITY_WIDTH, TRACK_FEATURES, WIDTHS
from pwrdrive.learned_driving.policy import CONTEXT
from pwrdrive.sim2d import match_game as mg
from pwrdrive.sim2d import match_physics as mp
from pwrdrive.strategist import kernel as sk
from pwrdrive.strategist import net, stamp
from pwrdrive.strategist.interface import Interface
from pwrdrive.strategist.mujoco_match import MujocoInterface
from scripts import strategist_experiment as ex
from scripts import strategist_mujoco as sm
from scripts import strategist_v4_score as score
from scripts import strategist_v4_test as runner

SEEDS = [920_000, 920_001, 920_002]
TELEOP = 1150


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    """A policy and a driver of the right shapes that were never trained."""
    at, rng = tmp_path_factory.mktemp("files"), np.random.default_rng(0)
    net.save(at / "policy.npz", net.init(rng), stamp=ex.told_here())
    sizes = {
        "e0": (TRACK_FEATURES + len(CONTEXT), ENTITY_WIDTH),
        "e1": (ENTITY_WIDTH, ENTITY_WIDTH),
    }
    wide = (EGO_SIZE + 2 * ENTITY_WIDTH, *WIDTHS)
    sizes |= {f"t{k}": wide[k : k + 2] for k in range(3)} | {"out": (WIDTHS[-1], 3)}
    params = {}
    for k, (a, b) in sizes.items():
        params[f"pi/{k}w"] = rng.normal(0.0, a**-0.5, (a, b)).astype(np.float32)
        params[f"pi/{k}b"] = np.zeros(b, np.float32)
    std = np.ones(EGO_SIZE, np.float32)
    std[runner.GOAL] = runner.GOAL_STD
    params |= {"norm/mean": np.zeros(EGO_SIZE, np.float32), "norm/std": std}
    np.savez(at / "driver.npz", **params, meta="{}")
    return at / "policy.npz", at / "driver.npz"


@pytest.mark.parametrize("arm", [ex.HAND, ex.V4])
@pytest.mark.parametrize("where", sm.WHERE)
def test_a_seed_is_played_the_same_way_twice(files, where, arm):
    ready, base = (ex.in_2d, Interface) if where == "sim2d" else (sm.in_mujoco, MujocoInterface)
    policy, driver = files if arm == ex.V4 else (None, None)
    rows, logs = [], []
    for _ in range(2):
        log = {}
        rows.append(ex.play(SEEDS[0], policy, driver, ready=ready, base=sm.recorded(base, log),
                            ticks=TELEOP + 250))  # fmt: skip
        logs.append({k: np.array(v) for k, v in log.items()})
    assert score._played(rows[0]) == score._played(rows[1])
    for k in logs[0]:
        np.testing.assert_array_equal(logs[0][k], logs[1][k], err_msg=k)
    me, pose = SEEDS[0] % 6, logs[0]["pose"]
    assert np.ptp(pose[: TELEOP - 50, me, :2], 0).max() < 0.05
    assert np.ptp(pose[TELEOP:, me, :2], 0).max() > 0.2
    row = rows[0]
    assert (row["arm"], row["me"], row["setup"]) == (arm, me, "real")
    assert row["sensors"] == stamp.tag(ex.told_here()) and (row["choices"] > 5) == (arm == ex.V4)


def test_the_last_ball_that_can_score_counts_and_nothing_else_does_after_the_end():
    me, end, last, seen = SEEDS[0] % 6, 8150, 8299, {}

    class Late(Interface):
        def play(self, ticks):
            G, F, t = self.sim.game, self.sim.balls, int(self.sim.game.tick[0])
            if t == end:
                seen.update(ex.counted(self, me))
            if t == end + 10:
                G.damage[0, me] = 1.0
                for k in ("bumped", "scraped", "struck", "crashed"):
                    getattr(self.stats, k)[0, me] += 9
            if t == last:
                seen["fuel"] = int(G.fuel_teleop[0].sum())
                F.state[0, 0], G.arrives[0, 0], G.counts[0, 0] = mp.FLYING, last, True
            super().play(ticks)
            seen["ticks"] = t + 1

    row = ex.play(SEEDS[0], base=Late)
    G = ex.in_2d(me, ex.FIELD)[0].sim.game
    assert seen.pop("ticks") == last + 1
    assert int(G.fuel_teleop[0].sum()) == seen.pop("fuel") + 1
    assert row["ours"] + row["theirs"] == int((G.fuel_auto + G.fuel_teleop)[0].sum())
    assert {k: row[k] for k in seen} == seen and row["until"] == 163.0


def test_the_robot_of_a_match_shoots_as_fast_as_asked():
    rates = []
    for shots in (2.5, 1.7):
        seen = []
        row = ex.play(SEEDS[0], shots=shots, ticks=4, started=lambda w, s=seen: s.append(w))
        rates.append(seen[0].play.sim.game.rate[0, 0])
        assert row["setup"] == ("real" if shots == 2.5 else "real at 1.7")
    assert rates[1] == pytest.approx(rates[0] * 1.7 / 2.5)


@pytest.mark.parametrize("lift, fold, arm", [(0, 0, sk.DOWN), (0, 1, 1), (1, 0, sk.UP)])
def test_the_arm_goes_where_the_hand_written_strategy_wants_it(lift, fold, arm):
    c = SimpleNamespace(**{k: np.zeros((1, 6)) for k in ("intake", "shoot", "extake", "arm")})
    c.chassis, c.aim = np.zeros((1, 6, 3)), np.zeros((1, 6, 2))
    d = SimpleNamespace(vx=1.0, vy=0.0, omega=0.0, intake=False, shoot=True, extake=False,
                        aim=None, lift=bool(lift), fold=bool(fold))  # fmt: skip
    ex.command(c, 2, d, (4.6, 4.0))
    assert c.arm[0, 2] == arm and c.aim[0, 2].tolist() == [4.6, 4.0]


def test_a_driver_that_stops_at_its_goals_is_refused(files, tmp_path):
    assert runner.drives_through(files[1])
    with np.load(files[1]) as f:
        other = dict(f) | {"norm/std": np.ones(EGO_SIZE, np.float32)}
    np.savez(tmp_path / "other.npz", **other)
    assert not runner.drives_through(tmp_path / "other.npz")


def test_a_policy_may_be_from_the_field_it_plays_on_or_from_the_usual_one(files, tmp_path):
    other = tmp_path / "other.npz"
    net.save(other, {}, stamp=ex.told_here("2026"))
    for path, field in ((files[0], "2026_v2"), (files[0], "2026"), (other, "2026")):
        runner.check_policy(path, field)
    with pytest.raises(SystemExit):
        runner.check_policy(other, "2026_v2")
    net.save(other, {}, stamp=ex.told_here() | {"fuel": "list"})
    with pytest.raises(SystemExit):
        runner.check_policy(other, "2026_v2")


def test_an_untested_policy_is_refused_with_the_ball_map_of_v4_1(files):
    runner.check_policy(files[0], "2026_v2", 0.5)
    with pytest.raises(SystemExit):
        runner.check_policy(files[0], "2026_v2", 0.25)


@pytest.mark.skipif(not v4_files.usable(v4_files.V4_FILES), reason="v4's files are not here")
def test_v4_may_play_with_two_ball_maps_and_no_other():
    policy, _ = v4_files.checked(v4_files.V4_FILES)
    for gain in (None, 0.5, 0.25):
        runner.check_policy(policy, "2026_v2", gain)
    for gain in (0.24, 0.3, 1.0):
        with pytest.raises(SystemExit):
            runner.check_policy(policy, "2026_v2", gain)


def test_the_ball_map_of_a_match_is_the_one_its_row_names():
    for gain in (None, 0.25):
        seen = []
        row = ex.play(SEEDS[0], gain=gain, ticks=4, started=seen.append)
        assert row["sensors"] == stamp.tag(ex.told_here(gain=gain))
        assert seen[0].play.heat.k[fast.K_GAIN] == (gain or 0.5)


def test_a_match_names_its_commit_and_changed_code(tmp_path):
    git = lambda *a: subprocess.run(["git", "-C", tmp_path, *a], check=True, capture_output=True)  # noqa: E731
    (tmp_path / "pwrdrive").mkdir()
    (tmp_path / "pwrdrive" / "a.py").write_text("a = 1\n")
    git("init")
    git("add", ".")
    git("-c", "user.name=a", "-c", "user.email=a@b", "commit", "-m", "a")
    clean = runner.code(tmp_path)
    assert len(clean["commit"]) == 40 and clean["dirty"] is False
    (tmp_path / "result.txt").write_text("not code")
    assert runner.code(tmp_path) == clean
    (tmp_path / "pwrdrive" / "b.py").write_text("b = 1\n")
    assert runner.code(tmp_path) == clean | {"dirty": True}
    first = runner.changes(tmp_path)
    for name in ("b.py", "a.py"):
        (tmp_path / "pwrdrive" / name).write_text("b = 2\n")
        assert runner.changes(tmp_path) != first
        first = runner.changes(tmp_path)
    with pytest.raises(SystemExit):
        runner.code(tmp_path / "nowhere")


class Pool:
    """Plays in this process; `fate` gives what happens to each match in turn."""

    def __init__(self, fate):
        self.fate, self.broken = fate, False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def shutdown(self, **_):
        pass

    def submit(self, _, seed):
        if self.broken:
            raise BrokenExecutor
        f, what = Future(), self.fate.get(seed, []).pop(0) if self.fate.get(seed) else None
        self.broken = isinstance(what, BrokenExecutor)
        f.set_exception(what) if what else f.set_result({"seed": seed})
        return f


def test_a_crash_costs_no_other_match(monkeypatch):
    jobs = [("v4", (0, s)) for s in range(4)]
    monkeypatch.setattr(Pool, "submit", lambda p, f, _, s, was=Pool.submit: was(p, f, s))
    seeds = lambda fate: sorted(r["seed"] for _, r in runner.played(jobs, lambda: Pool(fate)))  # noqa: E731
    assert seeds({}) == [0, 1, 2, 3]
    assert seeds({1: [ValueError()]}) == [0, 1, 2, 3]
    assert seeds({1: [ValueError(), ValueError()]}) == [0, 2, 3]
    assert seeds({3: [BrokenExecutor(), BrokenExecutor()]}) == [0, 1, 2, 3]
    with pytest.raises(SystemExit, match="too many"):
        seeds({0: [BrokenExecutor() for _ in range(3)]})


ABOUT = {"commit": "c" * 40, "dirty": False, "sim": "mujoco", "shots": 2.5, "field": "2026_v2",
         "setup": "real", "sensors": "map/real/f/1", "start": stamp.START,
         "until": ex.UNTIL}  # fmt: skip
FILES = {ex.HAND: {"policy_sha": None, "driver_sha": None},
         ex.V4: {"policy_sha": "p", "driver_sha": "d"}}  # fmt: skip
NUMBERS = dict.fromkeys([*score.KEYS, "stalled", "leant"], 1)


def matches(**v4) -> list[dict]:
    return [ABOUT | FILES[a] | NUMBERS | {"arm": a, "seed": s, "me": s % 6, "for": 100, "wall": s}
            | (v4 if a == ex.V4 else {}) for s in SEEDS for a in FILES]  # fmt: skip


def problems(rows):
    return score.problems(rows, SEEDS, "mujoco", 2.5, "2026_v2")


def test_a_folder_is_not_added_to_by_other_code_files_or_settings(tmp_path):
    runner.check_kept(matches(), ABOUT, FILES, tmp_path)
    runner.check_kept([], ABOUT | {"dirty": True}, FILES, tmp_path)
    for k in ABOUT:
        rows = matches()
        rows[2] = rows[2] | {k: "other"}
        with pytest.raises(SystemExit, match=k):
            runner.check_kept(rows, ABOUT, FILES, tmp_path)
        del rows[2][k]
        with pytest.raises(SystemExit, match=k):
            runner.check_kept(rows, ABOUT, FILES, tmp_path)
    with pytest.raises(SystemExit, match="policy_sha"):
        runner.check_kept(matches(policy_sha="q"), ABOUT, FILES, tmp_path)
    dirty = [r | {"dirty": True} for r in matches()]
    with pytest.raises(SystemExit, match="uncommitted"):
        runner.check_kept(dirty, ABOUT | {"dirty": True}, FILES, tmp_path)


@pytest.mark.parametrize("key", [*score.SAME, *score.FILES])
def test_rows_that_differ_in_anything_but_the_seed_are_not_compared(key):
    assert problems(matches()) == []
    rows = matches()
    rows[3] = rows[3] | {key: 1.7 if key == "shots" else "other"}
    assert any(key in why for why in problems(rows))
    del rows[3][key]
    assert any(key in why for why in problems(rows))


def test_rows_that_agree_on_another_setting_are_not_compared_either():
    for k, v in (("shots", 1.7), ("field", "2026"), ("sim", "sim2d"), ("dirty", True)):
        assert problems([r | {k: v} for r in matches()]), k


def test_every_seed_is_played_once_by_both_arms():
    rows = matches()
    assert "missing" in problems(rows[:-1])[0]
    assert problems([*rows, rows[0] | {"wall": 9}]) == []
    assert "twice" in problems([*rows, rows[0] | {"for": 9}])[0]
    assert "not part" in problems([*rows, rows[0] | {"seed": 5}])[0]
    assert "place" in problems([rows[0] | {"me": 5}, *rows[1:]])[0]
    assert "lacks" in problems([rows[0] | {"struck": None}, *rows[1:]])[0]


def marked(**v4) -> list[str]:
    return [n for n, passed, _ in score.marks(score.Pairs(matches(**v4), SEEDS)) if not passed]


def test_the_nine_marks():
    good = {"for": 120}
    assert len(score.marks(score.Pairs(matches(), SEEDS))) == 9
    assert marked(**good) == [] and marked() == ["lead"]
    assert marked(**good, bumped=1.2) == [] and marked(**good, bumped=1.3) == ["bumped"]
    assert marked(**good, crashed=2) == ["hard"] and marked(**good, scraped=2) == ["scraped"]
    assert marked(**good, penalties=5 / 3) == [] and marked(**good, penalties=2) == ["penalties"]
    for k in ("struck", "illegal", "tipped", "broke"):
        assert marked(**good, **{k: 2}) == [k]


def test_the_scores_of_two_folders(tmp_path, capsys):
    rows = matches(**{"for": 120})
    for name, part in (("a", rows[:2]), ("b", rows[2:])):
        (tmp_path / name).mkdir()
        text = "".join(json.dumps(r) + "\n" for r in part)
        (tmp_path / name / "matches.jsonl").write_text(text)
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    args = ["--first", str(SEEDS[0]), "--seeds", "3"]
    score.main([a, b, *args])
    out = capsys.readouterr().out
    assert out.rstrip().endswith("PASS") and "20.00 [20.00, 20.00], 3 of 3 pairs won" in out
    with pytest.raises(SystemExit, match="missing"):
        score.main([b, *args])
    score.main([b, *args, "--drop", str(SEEDS[0])])
    assert "left out" in capsys.readouterr().out


def test_the_hand_written_strategy_is_told_of_its_broken_intake_and_folds_it():
    seen = []

    def broken(watch):
        seen.append(watch.play)
        watch.play.sim.game.damage[0, SEEDS[0] % 6] = 1.0

    ex.play(SEEDS[0], started=broken, ticks=TELEOP + 300)
    G, me = seen[0].sim.game, SEEDS[0] % 6
    assert mg.state_of(G, 0) == mg.TELEOP and seen[0].sim.command.arm[0, me] != sk.DOWN
