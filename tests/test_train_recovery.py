"""Saving, resuming and recovering version 6's training runs: each trainer writes only its own
laptop copy, a run never resumes without --resume, and the laptop copy alone resumes a run."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from pwrdrive.learned_driving import arena_train, mirror, train_2026, train_v5, train_v6
from pwrdrive.learned_driving.arena_train import Frozen, Learner
from pwrdrive.learned_driving.train_2026 import Trainer2026
from pwrdrive.learned_driving.train_v5 import TrainerV5
from pwrdrive.learned_driving.train_v6 import TrainerV6

MATE = "driver_00040.npz"


def policy(path: Path, value: float) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    w = np.full((3, 2), value, np.float32)
    np.savez(
        path,
        **{"pi/w": w, "norm/mean": np.zeros(4, np.float32), "norm/std": np.ones(4, np.float32)},
    )
    return path


def learner() -> Learner:
    params = {
        "pi": {"w": mx.ones((3, 2))}, "vf": {"w": mx.ones((2,))}, "log_std": mx.zeros((3,)),
    }  # fmt: skip
    return Learner(params, (mx.zeros((4,)), mx.ones((4,))), 5e-5)


@pytest.fixture
def laptops(tmp_path, monkeypatch):
    out = {v: tmp_path / "laptop" / f"pwrdrive-{v}" for v in ("v4", "v5", "v6")}
    monkeypatch.setattr(train_2026, "LAPTOP", out["v4"])
    monkeypatch.setattr(Trainer2026, "laptop", out["v4"])
    monkeypatch.setattr(TrainerV5, "laptop", out["v5"])
    monkeypatch.setattr(TrainerV6, "laptop", out["v6"])
    monkeypatch.setattr(TrainerV6, "start_env", lambda self: None)
    return out


@pytest.fixture
def t9(tmp_path):
    root = tmp_path / "t9"
    return {
        "root": root,
        "out": root / "v6" / "train",
        "driver": policy(root / "v5" / "driver.npz", 0.5),
        "defenders": (
            policy(root / "v2" / "defender.npz", 1.0),
            policy(root / "v2" / "defender_lawful.npz", 2.0),
        ),
    }


LINEAGE = {"run_id": "a run", "sessions": [{"id": "its first", "iteration": 0, "steps": 0}]}


def kit(root: Path, state: float = 1.0, mate: str | None = MATE, **meta) -> dict[str, Path]:
    """The files of a save, `state` telling one save's checkpoint from another's."""
    root.mkdir(parents=True, exist_ok=True)
    meta = {"iteration": 40, "steps": 123, "seconds": 600.0} | LINEAGE | meta
    meta |= {"pool": {"driver": [mate] if mate else []}}
    files = {
        "driver": policy(root / "driver.npz", 0.5),
        "defender0": policy(root / "defender.npz", 1.0),
        "defender1": policy(root / "defender_lawful.npz", 2.0),
    }
    meta["frozen"] = {k: mirror.sha256(f) for k, f in files.items()}
    files["state"] = root / "last.npz"
    np.savez(files["state"], w=np.full(3, state), meta=json.dumps(meta))
    if mate:
        files["mate"] = policy(root / "snapshots" / mate, 3.0)
    return files


def args_for(out: Path, driver: Path, *extra: str):
    a = train_v6.parse_args(["train", "--out", str(out), "--run", "main", *extra])
    a.driver = driver
    return a


def saved(cls, args, defenders=None, pool=(MATE,)):
    """A trainer of `cls` mid-run with a tiny driver, saved once."""
    t = object.__new__(cls)
    t.args, t.dir = args, args.out / args.run
    t.dir.mkdir(parents=True, exist_ok=True)
    if defenders is not None:
        t.defenders = defenders
    for name in pool:
        policy(t.dir / "snapshots" / name, 3.0)
    t.meta = {
        "iteration": 40, "steps": 123, "seconds": 600.0, "pool": {"driver": list(pool)},
        "best": {"driver": None},
    }  # fmt: skip
    if cls is TrainerV6:
        used = {"driver": args.driver, "defender0": t.defenders[0], "defender1": t.defenders[1]}
        t.meta |= json.loads(json.dumps(LINEAGE))
        t.meta["frozen"] = {k: mirror.sha256(f) for k, f in used.items()}
    t.learners = {"driver": learner()}
    t.save()
    return t


def test_each_trainer_names_its_own_laptop_copy():
    names = [c.laptop.name for c in (Trainer2026, TrainerV5, TrainerV6)]
    assert names == ["pwrdrive-v4", "pwrdrive-v5", "pwrdrive-v6"]


def test_saving_a_v6_run_writes_only_the_v6_laptop_copy(laptops, t9):
    args = args_for(t9["out"], t9["driver"])
    saved(TrainerV6, args, t9["defenders"])
    assert not laptops["v4"].exists() and not laptops["v5"].exists()
    manifest = json.loads((laptops["v6"] / "main" / mirror.MANIFEST).read_text())
    assert set(manifest["files"]) == {"state", "driver", "defender0", "defender1", "mate"}
    assert manifest["meta"]["iteration"] == 40
    assert manifest["files"]["mate"]["source"] == str(t9["out"] / "main" / "snapshots" / MATE)
    for name, source in [("state", t9["out"] / "main" / "last.npz"), ("driver", t9["driver"])]:
        assert manifest["files"][name]["sha256"] == mirror.sha256(source)


def test_saving_a_v5_run_writes_only_the_v5_laptop_copy(laptops, tmp_path):
    a = train_v5.parse_args(["train", "--out", str(tmp_path / "v5"), "--run", "main"])
    saved(TrainerV5, a)
    assert (laptops["v5"] / "main" / "last.npz").exists()
    assert not laptops["v4"].exists() and not laptops["v6"].exists()


def test_a_fresh_start_refuses_a_run_with_a_checkpoint(laptops, t9):
    args = args_for(t9["out"], t9["driver"])
    saved(TrainerV6, args, t9["defenders"])
    with pytest.raises(SystemExit) as e:
        TrainerV6(args_for(t9["out"], t9["driver"]))
    assert e.value.code == mirror.STALE_EXIT


def test_a_fresh_start_refuses_when_only_the_laptop_has_the_run(laptops, t9, capsys):
    args = args_for(t9["out"], t9["driver"])
    saved(TrainerV6, args, t9["defenders"])
    (t9["out"] / "main" / "last.npz").unlink()
    with pytest.raises(SystemExit) as e:
        TrainerV6(args_for(t9["out"], t9["driver"]))
    assert e.value.code == mirror.STALE_EXIT
    assert str(laptops["v6"] / "main" / mirror.MANIFEST) in capsys.readouterr().err


def test_an_old_laptop_copy_without_a_manifest_is_neither_ignored_nor_trusted(laptops, t9):
    old = laptops["v6"] / "main" / "last.npz"
    old.parent.mkdir(parents=True)
    old.write_bytes(b"iteration 60")
    with pytest.raises(SystemExit) as e:
        TrainerV6(args_for(t9["out"], t9["driver"]))
    assert e.value.code == mirror.STALE_EXIT
    with pytest.raises(SystemExit) as e:
        TrainerV6(args_for(t9["out"], t9["driver"], "--resume"))
    assert e.value.code == mirror.UNVERIFIED_EXIT
    assert not (t9["out"] / "main" / "last.npz").exists()


def test_resume_says_what_it_resumed(laptops, t9, capsys, monkeypatch):
    args = args_for(t9["out"], t9["driver"])
    saved(TrainerV6, args, t9["defenders"])
    last = t9["out"] / "main" / "last.npz"
    monkeypatch.setattr(TrainerV6, "defenders", t9["defenders"])
    t = TrainerV6(args_for(t9["out"], t9["driver"], "--resume"))
    assert t.meta["iteration"] == 40
    assert t.resumed == {
        "file": str(last), "sha256": mirror.sha256(last), "iteration": 40, "steps": 123,
        "seconds": 600.0,
    }  # fmt: skip
    assert f"sha256 {mirror.sha256(last)}) at iteration 40" in capsys.readouterr().out
    np.testing.assert_array_equal(np.array(t.learners["driver"].params["pi"]["w"]), 1.0)


def test_with_the_t9_gone_the_laptop_copy_resumes_the_run_and_its_pool(
    laptops, t9, tmp_path, monkeypatch
):
    args = args_for(t9["out"], t9["driver"])
    saved(TrainerV6, args, t9["defenders"])
    state = mirror.sha256(t9["out"] / "main" / "last.npz")
    shutil.rmtree(t9["root"])
    opened = []
    load = np.load
    monkeypatch.setattr(np, "load", lambda f, *a, **k: opened.append(Path(f)) or load(f, *a, **k))

    laptop_out = tmp_path / "recovered"
    t = TrainerV6(args_for(laptop_out, t9["driver"], "--resume"))

    copy = laptops["v6"] / "main"
    assert t.meta["iteration"] == 40 and t.resumed["sha256"] == state
    assert t.args.driver.is_relative_to(copy)
    assert all(d.is_relative_to(copy) for d in t.defenders) and len(t.defenders) == 2
    assert (laptop_out / "main" / "snapshots" / MATE).exists()
    assert all(isinstance(f, Frozen) for f in t.pool["driver"] + t.pool["defender"])
    assert [float(np.array(f.net["w"])[0, 0]) for f in t.pool["defender"]] == [1.0, 2.0]
    assert float(np.array(t.pool["driver"][1].net["w"])[0, 0]) == 3.0
    assert opened and all(f.is_relative_to(copy) or f.is_relative_to(laptop_out) for f in opened)

    t.save()
    again, files = mirror.read(copy)
    assert set(files) == {"state", "driver", "defender0", "defender1", "mate"}
    assert Path(again["files"]["driver"]["source"]).is_relative_to(copy)

    before = {name: f.name for name, f in files.items() if name != "state"}
    for step in (1, 2):
        t.draw_pool()
        t.meta["iteration"] += step
        t.save()
        _, files = mirror.read(copy)
        assert {name: f.name for name, f in files.items() if name != "state"} == before
    t.draw_pool()
    assert [float(np.array(f.net["w"])[0, 0]) for f in t.pool["driver"]] == [0.5, 3.0]


def test_a_kept_file_is_named_by_its_hash_alone(tmp_path):
    files, folder = kit(tmp_path / "run"), tmp_path / "copy"
    names = {k: f"{mirror.sha256(f)}.npz" for k, f in files.items()}
    for _ in range(3):
        mirror.write(folder, files)
        _, files = mirror.read(folder)
        assert files == {k: folder / "blobs" / n for k, n in names.items()}
        files["mate"] = tmp_path / "run" / "snapshots" / MATE


def test_a_damaged_laptop_copy_is_refused(laptops, t9, tmp_path):
    args = args_for(t9["out"], t9["driver"])
    saved(TrainerV6, args, t9["defenders"])
    shutil.rmtree(t9["root"])
    _, files = mirror.read(laptops["v6"] / "main")
    with files["mate"].open("r+b") as f:
        f.seek(-1, 2)
        f.write(b"\0" if f.read(1) != b"\0" else b"\1")
    with pytest.raises(SystemExit) as e:
        TrainerV6(args_for(tmp_path / "recovered", t9["driver"], "--resume"))
    assert e.value.code == mirror.UNVERIFIED_EXIT
    assert not (tmp_path / "recovered" / "main" / "last.npz").exists()


def test_a_newer_save_replaces_the_laptop_copy_and_drops_old_files(tmp_path):
    folder = tmp_path / "copy"
    mirror.write(folder, kit(tmp_path / "run"))
    _, old = mirror.read(folder)
    files = kit(tmp_path / "run", state=2.0, mate="driver_00060.npz", iteration=60)
    policy(files["mate"], 4.0)
    mirror.write(folder, files)
    manifest, kept = mirror.read(folder)
    assert manifest["meta"]["iteration"] == 60
    assert not old["state"].exists() and not old["mate"].exists()
    assert {p.name for p in (folder / mirror.STORE).iterdir()} == {p.name for p in kept.values()}


def test_a_run_off_the_t9_does_not_wait_for_the_t9(tmp_path, monkeypatch):
    monkeypatch.setattr(train_v6, "troubles", lambda _: [f"{train_v6.DRIVE} is missing"])
    monkeypatch.setattr(train_v6, "swap_used_mb", lambda: 0.0)
    t = object.__new__(TrainerV6)
    t.args = args_for(tmp_path, tmp_path / "driver.npz")
    t.dir, t.meta = tmp_path / "main", {}
    assert t.machine_troubles() == []
    monkeypatch.setattr(TrainerV6, "on_drive", lambda self: True)
    assert t.machine_troubles() == [f"{train_v6.DRIVE} is missing"]


TRAINERS = [(train_2026, Trainer2026), (train_v5, TrainerV5), (train_v6, TrainerV6)]
ESCAPES = ["../pwrdrive-v4/main", "a/b", "..", ".", "", ".hidden", "/tmp/elsewhere", "a\n"]


@pytest.mark.parametrize("module", [m for m, _ in TRAINERS], ids=lambda m: m.__name__[-5:])
@pytest.mark.parametrize("command", [["train"], ["pick", "--to", "x.npz"]], ids=lambda c: c[0])
@pytest.mark.parametrize("name", ESCAPES)
def test_a_run_name_that_is_not_a_simple_name_is_refused(module, command, name):
    with pytest.raises(SystemExit) as e:
        module.parse_args([*command, "--run", name])
    assert e.value.code == 2


@pytest.mark.parametrize(("module", "trainer"), TRAINERS, ids=lambda x: x.__name__[-5:])
def test_a_trainer_stays_in_its_own_folders(module, trainer, laptops, tmp_path):
    a = module.parse_args(["train", "--out", str(tmp_path / "out"), "--run", "main"])
    a.run = "../elsewhere/main"
    with pytest.raises(ValueError, match="run name"):
        trainer(a)
    trainer.laptop.mkdir(parents=True)
    (tmp_path / "other").mkdir()
    (trainer.laptop / "main").symlink_to(tmp_path / "other")
    a.run = "main"
    with pytest.raises(ValueError, match="outside"):
        trainer(a)
    assert not (tmp_path / "out").exists() and not any((tmp_path / "other").iterdir())


def test_a_save_replaces_a_damaged_file_it_would_reuse(tmp_path):
    files, folder = kit(tmp_path / "run"), tmp_path / "copy"
    mirror.write(folder, files)
    _, kept = mirror.read(folder)
    kept["driver"].write_bytes(b"damaged")
    mirror.write(folder, files)
    _, kept = mirror.read(folder)
    assert kept["driver"].read_bytes() == files["driver"].read_bytes()


def test_concurrent_saves_and_reads_always_see_a_whole_copy(tmp_path):
    folder = tmp_path / "copy"
    own = [kit(tmp_path / f"run{k}", state=k) for k in range(4)]
    mirror.write(folder, own[0])

    def work(k: int) -> None:
        for _ in range(25):
            if k < len(own):
                mirror.write(folder, own[k])
            else:
                mirror.read(folder)

    with ThreadPoolExecutor(6) as pool:
        for job in [pool.submit(work, k) for k in range(6)]:
            job.result(timeout=60)
    _, files = mirror.read(folder)
    assert {f.name for f in (folder / mirror.STORE).iterdir()} == {f.name for f in files.values()}


def test_a_save_waits_for_another_process_that_holds_the_lock(tmp_path):
    files, folder = kit(tmp_path / "run"), tmp_path / "copy"
    hold = (
        "import sys; from pathlib import Path; from pwrdrive.learned_driving import mirror\n"
        "with mirror.locked(Path(sys.argv[1])):\n"
        "    print('held', flush=True); sys.stdin.readline()\n"
    )
    holder = subprocess.Popen(
        [sys.executable, "-c", hold, str(folder)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    )  # fmt: skip
    try:
        assert holder.stdout.readline() == "held\n"
        with ThreadPoolExecutor(1) as pool:
            save = pool.submit(mirror.write, folder, files)
            try:
                with pytest.raises(FutureTimeout):
                    save.result(timeout=0.3)
                assert not (folder / mirror.MANIFEST).exists()
            finally:
                holder.communicate("go\n", timeout=30)
            save.result(timeout=30)
    finally:
        holder.kill()
        holder.wait()
    assert mirror.read(folder)[1].keys() == files.keys()


def edited(change):
    def edit(path: Path) -> None:
        manifest = json.loads(path.read_text())
        change(manifest)
        path.write_text(json.dumps(manifest))

    return edit


BAD_MANIFESTS = {
    "not json": lambda p: p.write_text(p.read_text()[:-40]),
    "not text": lambda p: p.write_bytes(b"\xff\xfe\x00"),
    "a list": lambda p: p.write_text("[]"),
    "empty": lambda p: p.write_text("{}"),
    "files a list": edited(lambda m: m.update(files=[])),
    "no state": edited(lambda m: m["files"].pop("state")),
    "no driver": edited(lambda m: m["files"].pop("driver")),
    "no defender0": edited(lambda m: m["files"].pop("defender0")),
    "no defender1": edited(lambda m: m["files"].pop("defender1")),
    "no mate": edited(lambda m: m["files"].pop("mate")),
    "unknown role": edited(lambda m: m["files"].update(extra=m["files"]["driver"])),
    "an entry a string": edited(lambda m: m["files"].update(driver="x")),
    "no hash": edited(lambda m: m["files"]["driver"].pop("sha256")),
    "no source": edited(lambda m: m["files"]["driver"].pop("source")),
    "a path outside": edited(lambda m: m["files"]["driver"].update(file="../../x.npz")),
    "another run": edited(lambda m: m.update(run="other")),
    "another mate": edited(lambda m: m["files"]["mate"].update(source="/x/driver_00020.npz")),
    "meta not the state's": edited(lambda m: m["meta"].update(iteration=41)),
    "iteration a string": edited(lambda m: m["meta"].update(iteration="40")),
    "another driver than the state's": edited(
        lambda m: m["files"].update(driver=m["files"]["defender0"])
    ),
    "no run id": edited(lambda m: m["meta"].pop("run_id")),
    "sessions a string": edited(lambda m: m["meta"].update(sessions="s")),
    "a session past the state": edited(lambda m: m["meta"]["sessions"][0].update(iteration=41)),
    "a pool name a path": edited(lambda m: m["meta"]["pool"].update(driver=["../x.npz"])),
}


@pytest.mark.parametrize("damage", BAD_MANIFESTS.values(), ids=BAD_MANIFESTS.keys())
def test_a_manifest_that_does_not_hold_together_is_refused(laptops, t9, tmp_path, damage):
    saved(TrainerV6, args_for(t9["out"], t9["driver"]), t9["defenders"])
    shutil.rmtree(t9["root"])
    damage(laptops["v6"] / "main" / mirror.MANIFEST)
    with pytest.raises(SystemExit) as e:
        TrainerV6(args_for(tmp_path / "recovered", t9["driver"], "--resume"))
    assert e.value.code == mirror.UNVERIFIED_EXIT
    assert not (tmp_path / "recovered" / "main" / "last.npz").exists()


@pytest.mark.parametrize("role", ["state", "driver", "defender0", "defender1", "mate"])
def test_an_incomplete_save_keeps_the_last_laptop_copy(tmp_path, role):
    files, folder = kit(tmp_path / "run"), tmp_path / "copy"
    mirror.write(folder, files)
    before = (folder / mirror.MANIFEST).read_bytes()
    del files[role]
    with pytest.raises(mirror.MirrorError):
        mirror.write(folder, files)
    assert (folder / mirror.MANIFEST).read_bytes() == before
    mirror.read(folder)


def test_a_run_saved_before_its_first_snapshot_has_no_mate(laptops, t9, tmp_path):
    saved(TrainerV6, args_for(t9["out"], t9["driver"]), t9["defenders"], pool=())
    shutil.rmtree(t9["root"])
    t = TrainerV6(args_for(tmp_path / "recovered", t9["driver"], "--resume"))
    assert [float(np.array(f.net["w"])[0, 0]) for f in t.pool["driver"]] == [0.5, 0.5]


def weights(pool: list[Frozen]) -> list[float]:
    return [float(np.array(f.net["w"])[0, 0]) for f in pool]


@pytest.fixture
def recovered(laptops, t9, tmp_path):
    """Options that resume, in a laptop folder, a run whose T9 is gone; it was saved there once."""
    saved(TrainerV6, args_for(t9["out"], t9["driver"]), t9["defenders"])
    shutil.rmtree(t9["root"])
    TrainerV6(args_for(tmp_path / "recovered", t9["driver"], "--resume")).save()
    return lambda: args_for(tmp_path / "recovered", t9["driver"], "--resume")


def test_a_recovered_run_goes_on_and_restarts_again_and_again(recovered, laptops):
    for iteration in (50, 60, 70):
        t = TrainerV6(recovered())
        assert t.meta["iteration"] == iteration - 10
        for later in (5, 10):
            t.draw_pool()
            assert weights(t.pool["driver"]) == [0.5, 3.0]
            assert weights(t.pool["defender"]) == [1.0, 2.0]
            t.meta["iteration"] = iteration - 10 + later
            t.save()
        mirror.read(laptops["v6"] / "main")


def test_a_restart_brings_back_a_missing_snapshot(recovered, tmp_path):
    mate = tmp_path / "recovered" / "main" / "snapshots" / MATE
    for damage in (Path.unlink, lambda f: f.write_bytes(b"damaged")):
        damage(mate)
        assert weights(TrainerV6(recovered()).pool["driver"]) == [0.5, 3.0]


@pytest.mark.parametrize("role", ["driver", "defender0", "defender1", "mate"])
def test_a_restart_refuses_when_a_needed_file_is_nowhere(recovered, laptops, tmp_path, role):
    _, files = mirror.read(laptops["v6"] / "main")
    files[role].write_bytes(b"damaged")
    (tmp_path / "recovered" / "main" / "snapshots" / MATE).unlink()
    with pytest.raises(SystemExit) as e:
        TrainerV6(recovered())
    assert e.value.code == mirror.UNVERIFIED_EXIT


def test_a_resume_on_the_t9_uses_the_driver_it_was_trained_with(laptops, t9, monkeypatch):
    monkeypatch.setattr(TrainerV6, "defenders", t9["defenders"])
    saved(TrainerV6, args_for(t9["out"], t9["driver"]))
    policy(t9["driver"], 9.0)
    policy(t9["defenders"][1], 9.0)
    t = TrainerV6(args_for(t9["out"], t9["driver"], "--resume"))
    assert weights(t.pool["driver"]) == [0.5, 3.0] and weights(t.pool["defender"]) == [1.0, 2.0]


def test_a_resume_without_a_laptop_copy_still_checks_the_driver(laptops, t9, monkeypatch):
    monkeypatch.setattr(TrainerV6, "defenders", t9["defenders"])
    saved(TrainerV6, args_for(t9["out"], t9["driver"]))
    shutil.rmtree(laptops["v6"])
    TrainerV6(args_for(t9["out"], t9["driver"], "--resume"))
    policy(t9["driver"], 9.0)
    with pytest.raises(SystemExit) as e:
        TrainerV6(args_for(t9["out"], t9["driver"], "--resume"))
    assert e.value.code == mirror.UNVERIFIED_EXIT


def test_a_save_uses_its_own_copy_of_a_driver_that_changed_since(laptops, t9):
    t = saved(TrainerV6, args_for(t9["out"], t9["driver"]), t9["defenders"])
    before = mirror.sha256(t9["driver"])
    for change in (lambda f: policy(f, 9.0), Path.unlink):
        change(t9["driver"])
        t.save()
        manifest, _ = mirror.read(laptops["v6"] / "main")
        assert manifest["files"]["driver"]["sha256"] == before


def test_a_checkpoint_from_before_the_hashes_resumes_with_the_files_it_finds(
    laptops, t9, monkeypatch
):
    monkeypatch.setattr(TrainerV6, "defenders", t9["defenders"])
    t = saved(TrainerV6, args_for(t9["out"], t9["driver"]))
    shutil.rmtree(laptops["v6"])
    for k in ("frozen", *LINEAGE):
        del t.meta[k]
    arena_train.Trainer.save(t)
    t = TrainerV6(args_for(t9["out"], t9["driver"], "--resume"))
    t.save()
    manifest, _ = mirror.read(laptops["v6"] / "main")
    assert manifest["meta"]["frozen"]["driver"] == mirror.sha256(t9["driver"])


def advance(t: TrainerV6, iteration: int) -> None:
    name = f"driver_{iteration:05d}.npz"
    policy(t.dir / "snapshots" / name, float(iteration))
    t.meta["pool"]["driver"].append(name)
    t.meta |= {"iteration": iteration, "steps": iteration * 10}
    t.save()


@pytest.fixture
def places(laptops, t9, tmp_path, monkeypatch):
    """A run saved at iteration 40 on the T9 and in the laptop copy: resumes it on "t9", or on
    "laptop" with the T9's run folder out of reach."""
    monkeypatch.setattr(TrainerV6, "defenders", t9["defenders"])
    saved(TrainerV6, args_for(t9["out"], t9["driver"]))
    outs = {"t9": t9["out"], "laptop": tmp_path / "laptop_out"}
    return lambda place: TrainerV6(args_for(outs[place], t9["driver"], "--resume"))


def contents(*folders: Path) -> dict[Path, bytes]:
    return {
        f: f.read_bytes()
        for folder in folders for f in folder.rglob("*") if f.is_file() and f.name != "lock"
    }  # fmt: skip


def test_newer_laptop_progress_beats_a_stale_checkpoint_on_the_t9(places, laptops, t9, capsys):
    advance(places("laptop"), 60)
    t = places("t9")
    assert t.meta["iteration"] == 60 and weights(t.pool["driver"]) == [0.5, 60.0]
    assert "iteration 60" in capsys.readouterr().out
    assert mirror.read_meta(t9["out"] / "main" / "last.npz")["iteration"] == 60
    advance(t, 70)
    assert mirror.read(laptops["v6"] / "main")[0]["meta"]["iteration"] == 70


def test_a_checkpoint_newer_than_the_laptop_copy_is_resumed(places, laptops, tmp_path):
    copy = laptops["v6"] / "main"
    shutil.copytree(copy, tmp_path / "old")
    advance(places("t9"), 60)
    shutil.rmtree(copy)
    shutil.copytree(tmp_path / "old", copy)
    t = places("t9")
    assert t.meta["iteration"] == 60
    t.save()
    assert mirror.read(copy)[0]["meta"]["iteration"] == 60


@pytest.mark.parametrize(("on_t9", "on_laptop"), [(50, 60), (60, 50), (50, 50)])
def test_histories_that_went_apart_are_refused(places, laptops, t9, tmp_path, on_t9, on_laptop):
    copy = laptops["v6"] / "main"
    shutil.copytree(copy, tmp_path / "old")
    advance(places("t9"), on_t9)
    shutil.rmtree(copy)
    shutil.copytree(tmp_path / "old", copy)
    advance(places("laptop"), on_laptop)
    before = contents(copy, t9["out"])
    with pytest.raises(SystemExit) as e:
        places("t9")
    assert e.value.code == mirror.CONFLICT_EXIT
    assert contents(copy, t9["out"]) == before


def test_another_run_of_the_same_name_is_refused(places, laptops, tmp_path):
    copy = laptops["v6"] / "main"
    shutil.rmtree(copy)
    mirror.write(copy, kit(tmp_path / "other", run_id="another run", iteration=60))
    with pytest.raises(SystemExit) as e:
        places("t9")
    assert e.value.code == mirror.CONFLICT_EXIT


def test_an_older_save_never_replaces_a_newer_laptop_copy(places, laptops, t9, tmp_path):
    behind = places("t9")
    advance(places("laptop"), 60)
    copy = laptops["v6"] / "main"
    before = contents(copy)
    with pytest.raises(SystemExit) as e:
        advance(behind, 50)
    assert e.value.code == mirror.CONFLICT_EXIT
    with pytest.raises(mirror.ConflictError):
        mirror.write(copy, kit(tmp_path / "older"))
    assert contents(copy) == before


def test_the_second_of_two_trainers_on_one_run_stops_at_its_first_save(places, laptops, t9):
    first, second = places("t9"), places("t9")
    advance(first, 50)
    before = contents(laptops["v6"] / "main")
    state = (t9["out"] / "main" / "last.npz").read_bytes()
    with pytest.raises(SystemExit) as e:
        advance(second, 60)
    assert e.value.code == mirror.CONFLICT_EXIT
    assert (t9["out"] / "main" / "last.npz").read_bytes() == state
    assert contents(laptops["v6"] / "main") == before
    advance(first, 60)


def old_checkpoint(path: Path, iteration: int) -> Path:
    """A checkpoint as version 6 saved them before runs had ids and hashes."""
    t = object.__new__(TrainerV6)
    t.dir = path.parent
    t.dir.mkdir(parents=True, exist_ok=True)
    t.meta = {
        "iteration": iteration, "steps": iteration, "seconds": 1.0, "pool": {"driver": []},
        "best": {"driver": None},
    }  # fmt: skip
    t.learners = {"driver": learner()}
    arena_train.Trainer.save(t)
    return path


def test_an_old_run_with_its_old_laptop_copy_resumes_and_keeps_its_identity(
    laptops, t9, monkeypatch
):
    monkeypatch.setattr(TrainerV6, "defenders", t9["defenders"])
    last = old_checkpoint(t9["out"] / "main" / "last.npz", 60)
    spare = laptops["v6"] / "main" / "last.npz"
    spare.parent.mkdir(parents=True)
    shutil.copyfile(last, spare)
    old = last.read_bytes()
    advance(TrainerV6(args_for(t9["out"], t9["driver"], "--resume")), 70)
    last.write_bytes(old)
    t = TrainerV6(args_for(t9["out"], t9["driver"], "--resume"))
    assert t.meta["iteration"] == 70
    assert spare.read_bytes() == old


def test_an_old_laptop_copy_ahead_of_the_checkpoint_is_not_passed_over(laptops, t9, monkeypatch):
    monkeypatch.setattr(TrainerV6, "defenders", t9["defenders"])
    old_checkpoint(t9["out"] / "main" / "last.npz", 40)
    old_checkpoint(laptops["v6"] / "main" / "last.npz", 60)
    with pytest.raises(SystemExit) as e:
        TrainerV6(args_for(t9["out"], t9["driver"], "--resume"))
    assert e.value.code == mirror.CONFLICT_EXIT


def test_a_fresh_run_gets_its_own_id(laptops, t9, monkeypatch):
    monkeypatch.setattr(TrainerV6, "defenders", t9["defenders"])
    monkeypatch.setattr(train_v6, "widen_to_casts", lambda *a, **k: learner())
    monkeypatch.setattr(train_v6, "calibrate_new", lambda *a: None)
    env = SimpleNamespace(
        brain=np.zeros(1), role=np.zeros(1), _obs=np.zeros(1), privileged=lambda: np.zeros(1)
    )
    monkeypatch.setattr(TrainerV6, "start_env", lambda self: setattr(self, "env", env))
    ids = set()
    for place in ("a", "b"):
        t = TrainerV6(args_for(t9["out"] / place, t9["driver"]))
        t.save()
        ids.add(t.meta["run_id"])
        t = TrainerV6(args_for(t9["out"] / place, t9["driver"], "--resume"))
        assert t.meta["run_id"] in ids and len(t.meta["sessions"]) == 2
        shutil.rmtree(laptops["v6"])
    assert len(ids) == 2
