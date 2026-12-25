"""Saving, resuming and recovering the runs of versions 4, 5 and 6: each trainer writes only its own
laptop copy, a run never resumes without --resume, the laptop copy alone resumes a run, and no
state is written over before the checks that could refuse it."""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from itertools import permutations
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import NamedTuple
from zipfile import ZipFile

import mlx.core as mx
import numpy as np
import pytest

from pwrdrive.learned_driving import arena_train, mirror, train_2026, train_v5, train_v6
from pwrdrive.learned_driving.arena_train import CRITIC_EGO, Frozen, Learner
from pwrdrive.learned_driving.train_2026 import Trainer2026
from pwrdrive.learned_driving.train_v5 import TrainerV5
from pwrdrive.learned_driving.train_v6 import TrainerV6

MATE = "driver_00040.npz"


class Kind(NamedTuple):
    name: str
    module: ModuleType
    trainer: type[Trainer2026]


KINDS = [
    Kind("v4", train_2026, Trainer2026), Kind("v5", train_v5, TrainerV5),
    Kind("v6", train_v6, TrainerV6),
]  # fmt: skip


@pytest.fixture(params=KINDS, ids=lambda k: k.name)
def kind(request) -> Kind:
    return request.param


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
    return Learner(params, (mx.zeros((CRITIC_EGO,)), mx.ones((CRITIC_EGO,))), 5e-5)


@pytest.fixture
def laptops(tmp_path, monkeypatch):
    out = {v: tmp_path / "laptop" / f"pwrdrive-{v}" for v in ("v4", "v5", "v6")}
    for k in KINDS:
        monkeypatch.setattr(k.trainer, "laptop", out[k.name])
    monkeypatch.setattr(Trainer2026, "start_env", lambda self: None)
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


def args_for(kind: Kind, out: Path, driver: Path, *extra: str):
    a = kind.module.parse_args(["train", "--out", str(out), "--run", "main", *extra])
    a.driver = driver
    return a


def saved(kind, args, defenders=None, pool=(MATE,)):
    """A trainer mid-run with a tiny driver, saved once."""
    t = object.__new__(kind.trainer)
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
    used = {"driver": args.driver, "defender0": t.defenders[0], "defender1": t.defenders[1]}
    t.meta |= json.loads(json.dumps(LINEAGE)) | {"version": kind.name}
    t.meta["frozen"] = {k: mirror.sha256(f) for k, f in used.items()}
    t.learners = {"driver": learner()}
    t.save()
    return t


def test_each_trainer_names_its_own_laptop_copy():
    names = [c.laptop.name for c in (Trainer2026, TrainerV5, TrainerV6)]
    assert names == ["pwrdrive-v4", "pwrdrive-v5", "pwrdrive-v6"]


def test_a_save_writes_only_its_own_laptop_copy_and_all_that_a_resume_loads(kind, laptops, t9):
    old = {k.name: old_checkpoint(laptops[k.name] / "main" / "last.npz", 60) for k in KINDS}
    before = contents(*laptops.values())
    saved(kind, args_for(kind, t9["out"], t9["driver"]), t9["defenders"])
    assert {f: d for f, d in contents(*laptops.values()).items() if f in before} == before
    for name, last in old.items():
        assert (name == kind.name) == (last.parent / mirror.MANIFEST).exists()
    manifest = json.loads((laptops[kind.name] / "main" / mirror.MANIFEST).read_text())
    run = t9["out"] / "main"
    sources = {
        "state": run / "last.npz", "driver": t9["driver"], "mate": run / "snapshots" / MATE,
        "defender0": t9["defenders"][0], "defender1": t9["defenders"][1],
    }  # fmt: skip
    assert manifest["meta"]["iteration"] == 40
    assert {k: (e["source"], e["sha256"]) for k, e in manifest["files"].items()} == {
        k: (str(f), mirror.sha256(f)) for k, f in sources.items()
    }


def test_a_fresh_start_refuses_a_run_with_a_checkpoint(kind, laptops, t9):
    args = args_for(kind, t9["out"], t9["driver"])
    saved(kind, args, t9["defenders"])
    with pytest.raises(SystemExit) as e:
        kind.trainer(args_for(kind, t9["out"], t9["driver"]))
    assert e.value.code == mirror.STALE_EXIT


def test_a_fresh_start_refuses_when_only_the_laptop_has_the_run(kind, laptops, t9, capsys):
    args = args_for(kind, t9["out"], t9["driver"])
    saved(kind, args, t9["defenders"])
    (t9["out"] / "main" / "last.npz").unlink()
    with pytest.raises(SystemExit) as e:
        kind.trainer(args_for(kind, t9["out"], t9["driver"]))
    assert e.value.code == mirror.STALE_EXIT
    assert str(laptops[kind.name] / "main" / mirror.MANIFEST) in capsys.readouterr().err


def test_an_old_laptop_copy_without_a_manifest_is_neither_ignored_nor_trusted(kind, laptops, t9):
    old = laptops[kind.name] / "main" / "last.npz"
    old.parent.mkdir(parents=True)
    old.write_bytes(b"iteration 60")
    with pytest.raises(SystemExit) as e:
        kind.trainer(args_for(kind, t9["out"], t9["driver"]))
    assert e.value.code == mirror.STALE_EXIT
    with pytest.raises(SystemExit) as e:
        kind.trainer(args_for(kind, t9["out"], t9["driver"], "--resume"))
    assert e.value.code == mirror.UNVERIFIED_EXIT
    assert not (t9["out"] / "main" / "last.npz").exists()


def test_resume_says_what_it_resumed(kind, laptops, t9, capsys, monkeypatch):
    args = args_for(kind, t9["out"], t9["driver"])
    saved(kind, args, t9["defenders"])
    last = t9["out"] / "main" / "last.npz"
    monkeypatch.setattr(kind.trainer, "defenders", t9["defenders"])
    t = kind.trainer(args_for(kind, t9["out"], t9["driver"], "--resume"))
    assert t.meta["iteration"] == 40
    assert t.resumed == {
        "file": str(last), "sha256": mirror.sha256(last), "iteration": 40, "steps": 123,
        "seconds": 600.0,
    }  # fmt: skip
    assert f"sha256 {mirror.sha256(last)}) at iteration 40" in capsys.readouterr().out
    np.testing.assert_array_equal(np.array(t.learners["driver"].params["pi"]["w"]), 1.0)


def test_with_the_t9_gone_the_laptop_copy_resumes_the_run_and_its_pool(
    kind, laptops, t9, tmp_path, monkeypatch
):
    args = args_for(kind, t9["out"], t9["driver"])
    saved(kind, args, t9["defenders"])
    state = mirror.sha256(t9["out"] / "main" / "last.npz")
    shutil.rmtree(t9["root"])
    opened = []
    load = np.load
    monkeypatch.setattr(np, "load", lambda f, *a, **k: opened.append(Path(f)) or load(f, *a, **k))

    laptop_out = tmp_path / "recovered"
    t = kind.trainer(args_for(kind, laptop_out, t9["driver"], "--resume"))

    copy = laptops[kind.name] / "main"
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


def test_a_damaged_laptop_copy_is_refused(kind, laptops, t9, tmp_path):
    args = args_for(kind, t9["out"], t9["driver"])
    saved(kind, args, t9["defenders"])
    shutil.rmtree(t9["root"])
    _, files = mirror.read(laptops[kind.name] / "main")
    with files["mate"].open("r+b") as f:
        f.seek(-1, 2)
        f.write(b"\0" if f.read(1) != b"\0" else b"\1")
    with pytest.raises(SystemExit) as e:
        kind.trainer(args_for(kind, tmp_path / "recovered", t9["driver"], "--resume"))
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


def test_a_run_off_the_t9_does_not_wait_for_the_t9(kind, tmp_path, monkeypatch):
    monkeypatch.setattr(train_2026, "DRIVE", tmp_path / "T9")
    monkeypatch.setattr(train_2026, "swap_used_mb", lambda: 0.0)
    monkeypatch.setattr(train_2026, "HEAVY", 100)
    t = object.__new__(kind.trainer)
    t.args = args_for(kind, tmp_path, tmp_path / "driver.npz", "--free-disk-gb", "0")
    t.dir, t.meta = tmp_path / "main", {}
    assert t.machine_troubles() == []
    t.dir = tmp_path / "T9" / "main"
    assert t.machine_troubles() == [f"{tmp_path / 'T9'} is missing"]


ESCAPES = ["../pwrdrive-v4/main", "a/b", "..", ".", "", ".hidden", "/tmp/elsewhere", "a\n"]


@pytest.mark.parametrize("command", [["train"], ["pick", "--to", "x.npz"]], ids=lambda c: c[0])
@pytest.mark.parametrize("name", ESCAPES)
def test_a_run_name_that_is_not_a_simple_name_is_refused(kind, command, name):
    with pytest.raises(SystemExit) as e:
        kind.module.parse_args([*command, "--run", name])
    assert e.value.code == 2


def test_a_trainer_stays_in_its_own_folders(kind, laptops, tmp_path):
    trainer = kind.trainer
    a = kind.module.parse_args(["train", "--out", str(tmp_path / "out"), "--run", "main"])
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
    "a mate hash that is not the mate's": edited(
        lambda m: m["meta"].update(mate={"file": MATE, "sha256": "0" * 64})
    ),
    "a mate hash a string": edited(lambda m: m["meta"].update(mate="0" * 64)),
    "a mate hash of nothing": edited(lambda m: m["meta"].update(mate=None)),
    "the hash of another mate": edited(lambda m: m["meta"]["mate"].update(file="driver_00020.npz")),
    "a pool name a path": edited(lambda m: m["meta"]["pool"].update(driver=["../x.npz"])),
}


@pytest.mark.parametrize("damage", BAD_MANIFESTS.values(), ids=BAD_MANIFESTS.keys())
def test_a_manifest_that_does_not_hold_together_is_refused(kind, laptops, t9, tmp_path, damage):
    saved(kind, args_for(kind, t9["out"], t9["driver"]), t9["defenders"])
    shutil.rmtree(t9["root"])
    damage(laptops[kind.name] / "main" / mirror.MANIFEST)
    with pytest.raises(SystemExit) as e:
        kind.trainer(args_for(kind, tmp_path / "recovered", t9["driver"], "--resume"))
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


def test_a_run_saved_before_its_first_snapshot_has_no_mate(kind, laptops, t9, tmp_path):
    saved(kind, args_for(kind, t9["out"], t9["driver"]), t9["defenders"], pool=())
    shutil.rmtree(t9["root"])
    t = kind.trainer(args_for(kind, tmp_path / "recovered", t9["driver"], "--resume"))
    assert [float(np.array(f.net["w"])[0, 0]) for f in t.pool["driver"]] == [0.5, 0.5]


def weights(pool: list[Frozen]) -> list[float]:
    return [float(np.array(f.net["w"])[0, 0]) for f in pool]


@pytest.fixture
def recovered(kind, laptops, t9, tmp_path):
    """Options that resume, in a laptop folder, a run whose T9 is gone; it was saved there once."""
    saved(kind, args_for(kind, t9["out"], t9["driver"]), t9["defenders"])
    shutil.rmtree(t9["root"])
    kind.trainer(args_for(kind, tmp_path / "recovered", t9["driver"], "--resume")).save()
    return lambda: args_for(kind, tmp_path / "recovered", t9["driver"], "--resume")


def test_a_recovered_run_goes_on_and_restarts_again_and_again(kind, recovered, laptops):
    for iteration in (50, 60, 70):
        t = kind.trainer(recovered())
        assert t.meta["iteration"] == iteration - 10
        for later in (5, 10):
            t.draw_pool()
            assert weights(t.pool["driver"]) == [0.5, 3.0]
            assert weights(t.pool["defender"]) == [1.0, 2.0]
            t.meta["iteration"] = iteration - 10 + later
            t.save()
        mirror.read(laptops[kind.name] / "main")


def test_a_restart_brings_back_a_missing_snapshot(kind, recovered, tmp_path):
    mate = tmp_path / "recovered" / "main" / "snapshots" / MATE
    for damage in (Path.unlink, lambda f: f.write_bytes(b"damaged")):
        damage(mate)
        assert weights(kind.trainer(recovered()).pool["driver"]) == [0.5, 3.0]


@pytest.mark.parametrize("role", ["driver", "defender0", "defender1", "mate"])
def test_a_restart_refuses_when_a_needed_file_is_nowhere(kind, recovered, laptops, tmp_path, role):
    _, files = mirror.read(laptops[kind.name] / "main")
    files[role].write_bytes(b"damaged")
    (tmp_path / "recovered" / "main" / "snapshots" / MATE).unlink()
    with pytest.raises(SystemExit) as e:
        kind.trainer(recovered())
    assert e.value.code == mirror.UNVERIFIED_EXIT


def test_a_resume_on_the_t9_uses_the_driver_it_was_trained_with(kind, laptops, t9, monkeypatch):
    monkeypatch.setattr(kind.trainer, "defenders", t9["defenders"])
    saved(kind, args_for(kind, t9["out"], t9["driver"]))
    policy(t9["driver"], 9.0)
    policy(t9["defenders"][1], 9.0)
    t = kind.trainer(args_for(kind, t9["out"], t9["driver"], "--resume"))
    assert weights(t.pool["driver"]) == [0.5, 3.0] and weights(t.pool["defender"]) == [1.0, 2.0]


def test_a_resume_without_a_laptop_copy_still_checks_the_driver(kind, laptops, t9, monkeypatch):
    monkeypatch.setattr(kind.trainer, "defenders", t9["defenders"])
    saved(kind, args_for(kind, t9["out"], t9["driver"]))
    shutil.rmtree(laptops[kind.name])
    kind.trainer(args_for(kind, t9["out"], t9["driver"], "--resume"))
    policy(t9["driver"], 9.0)
    with pytest.raises(SystemExit) as e:
        kind.trainer(args_for(kind, t9["out"], t9["driver"], "--resume"))
    assert e.value.code == mirror.UNVERIFIED_EXIT


def test_a_save_uses_its_own_copy_of_a_driver_that_changed_since(kind, laptops, t9):
    t = saved(kind, args_for(kind, t9["out"], t9["driver"]), t9["defenders"])
    before = mirror.sha256(t9["driver"])
    for change in (lambda f: policy(f, 9.0), Path.unlink):
        change(t9["driver"])
        t.save()
        manifest, _ = mirror.read(laptops[kind.name] / "main")
        assert manifest["files"]["driver"]["sha256"] == before


def test_a_checkpoint_from_before_the_hashes_resumes_with_the_files_it_finds(
    kind, laptops, t9, monkeypatch
):
    monkeypatch.setattr(kind.trainer, "defenders", t9["defenders"])
    t = saved(kind, args_for(kind, t9["out"], t9["driver"]))
    shutil.rmtree(laptops[kind.name])
    for k in ("frozen", *LINEAGE):
        del t.meta[k]
    arena_train.Trainer.save(t)
    t = kind.trainer(args_for(kind, t9["out"], t9["driver"], "--resume"))
    t.save()
    manifest, _ = mirror.read(laptops[kind.name] / "main")
    assert manifest["meta"]["frozen"]["driver"] == mirror.sha256(t9["driver"])


def advance(t: Trainer2026, iteration: int) -> None:
    name = f"driver_{iteration:05d}.npz"
    policy(t.dir / "snapshots" / name, float(iteration))
    t.meta["pool"]["driver"].append(name)
    t.meta |= {"iteration": iteration, "steps": iteration * 10}
    t.save()


@pytest.fixture
def places(kind, laptops, t9, tmp_path, monkeypatch):
    """A run saved at iteration 40 on the T9 and in the laptop copy: resumes it on "t9", or on
    "laptop" with the T9's run folder out of reach."""
    monkeypatch.setattr(kind.trainer, "defenders", t9["defenders"])
    saved(kind, args_for(kind, t9["out"], t9["driver"]))
    outs = {"t9": t9["out"], "laptop": tmp_path / "laptop_out"}
    return lambda place: kind.trainer(args_for(kind, outs[place], t9["driver"], "--resume"))


def contents(*folders: Path) -> dict[Path, bytes]:
    return {
        f: f.read_bytes()
        for folder in folders for f in folder.rglob("*") if f.is_file() and f.name != "lock"
    }  # fmt: skip


def test_newer_laptop_progress_beats_a_stale_checkpoint_on_the_t9(
    kind, places, laptops, t9, capsys
):
    advance(places("laptop"), 60)
    t = places("t9")
    assert t.meta["iteration"] == 60 and weights(t.pool["driver"]) == [0.5, 60.0]
    assert "iteration 60" in capsys.readouterr().out
    assert mirror.read_meta(t9["out"] / "main" / "last.npz")["iteration"] == 60
    advance(t, 70)
    assert mirror.read(laptops[kind.name] / "main")[0]["meta"]["iteration"] == 70


def test_a_checkpoint_newer_than_the_laptop_copy_is_resumed(kind, places, laptops, tmp_path):
    copy = laptops[kind.name] / "main"
    shutil.copytree(copy, tmp_path / "old")
    advance(places("t9"), 60)
    shutil.rmtree(copy)
    shutil.copytree(tmp_path / "old", copy)
    t = places("t9")
    assert t.meta["iteration"] == 60
    t.save()
    assert mirror.read(copy)[0]["meta"]["iteration"] == 60


@pytest.mark.parametrize(("on_t9", "on_laptop"), [(50, 60), (60, 50), (50, 50)])
def test_histories_that_went_apart_are_refused(
    kind, places, laptops, t9, tmp_path, on_t9, on_laptop
):
    copy = laptops[kind.name] / "main"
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


def test_another_run_of_the_same_name_is_refused(kind, places, laptops, tmp_path):
    copy = laptops[kind.name] / "main"
    shutil.rmtree(copy)
    mirror.write(copy, kit(tmp_path / "other", run_id="another run", iteration=60))
    with pytest.raises(SystemExit) as e:
        places("t9")
    assert e.value.code == mirror.CONFLICT_EXIT


def test_an_older_save_never_replaces_a_newer_laptop_copy(kind, places, laptops, t9, tmp_path):
    behind = places("t9")
    advance(places("laptop"), 60)
    copy = laptops[kind.name] / "main"
    before = contents(copy, t9["out"])
    behind.meta |= {"iteration": 50, "steps": 500}
    with pytest.raises(SystemExit) as e:
        behind.save()
    assert e.value.code == mirror.CONFLICT_EXIT
    with pytest.raises(mirror.ConflictError):
        mirror.write(copy, kit(tmp_path / "older"))
    assert contents(copy, t9["out"]) == before
    t = places("t9")
    assert t.meta["iteration"] == 60 and weights(t.pool["driver"]) == [0.5, 60.0]


def test_a_save_beside_a_damaged_manifest_leaves_the_checkpoint_alone(kind, places, laptops, t9):
    t = places("t9")
    (laptops[kind.name] / "main" / mirror.MANIFEST).write_text("{}")
    before = contents(laptops[kind.name], t9["out"])
    t.meta |= {"iteration": 50, "steps": 500}
    with pytest.raises(SystemExit) as e:
        t.save()
    assert e.value.code == mirror.UNVERIFIED_EXIT
    assert contents(laptops[kind.name], t9["out"]) == before


def test_the_second_of_two_trainers_on_one_run_stops_at_its_first_save(kind, places, laptops, t9):
    first, second = places("t9"), places("t9")
    advance(first, 50)
    before = contents(laptops[kind.name] / "main")
    state = (t9["out"] / "main" / "last.npz").read_bytes()
    with pytest.raises(SystemExit) as e:
        advance(second, 60)
    assert e.value.code == mirror.CONFLICT_EXIT
    assert (t9["out"] / "main" / "last.npz").read_bytes() == state
    assert contents(laptops[kind.name] / "main") == before
    advance(first, 60)


def old_checkpoint(path: Path, iteration: int) -> Path:
    """A checkpoint as the trainers saved them before runs had ids and hashes."""
    t = object.__new__(Trainer2026)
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
    kind, laptops, t9, monkeypatch
):
    monkeypatch.setattr(kind.trainer, "defenders", t9["defenders"])
    last = old_checkpoint(t9["out"] / "main" / "last.npz", 60)
    spare = laptops[kind.name] / "main" / "last.npz"
    spare.parent.mkdir(parents=True)
    shutil.copyfile(last, spare)
    old = last.read_bytes()
    advance(kind.trainer(args_for(kind, t9["out"], t9["driver"], "--resume")), 70)
    last.write_bytes(old)
    t = kind.trainer(args_for(kind, t9["out"], t9["driver"], "--resume"))
    assert t.meta["iteration"] == 70
    assert spare.read_bytes() == old


def test_an_old_laptop_copy_ahead_of_the_checkpoint_is_not_passed_over(
    kind, laptops, t9, monkeypatch
):
    monkeypatch.setattr(kind.trainer, "defenders", t9["defenders"])
    old_checkpoint(t9["out"] / "main" / "last.npz", 40)
    old_checkpoint(laptops[kind.name] / "main" / "last.npz", 60)
    with pytest.raises(SystemExit) as e:
        kind.trainer(args_for(kind, t9["out"], t9["driver"], "--resume"))
    assert e.value.code == mirror.CONFLICT_EXIT


def test_a_fresh_run_gets_its_own_id(kind, laptops, t9, monkeypatch):
    monkeypatch.setattr(kind.trainer, "defenders", t9["defenders"])
    monkeypatch.setattr(train_2026, "widen_to_casts", lambda *a, **k: learner())
    monkeypatch.setattr(kind.trainer, "calibrate", lambda *a: None)
    env = SimpleNamespace(
        brain=np.zeros(1), role=np.zeros(1), _obs=np.zeros(1), privileged=lambda: np.zeros(1)
    )
    monkeypatch.setattr(kind.trainer, "start_env", lambda self: setattr(self, "env", env))
    ids = set()
    for place in ("a", "b"):
        t = kind.trainer(args_for(kind, t9["out"] / place, t9["driver"]))
        t.save()
        ids.add(t.meta["run_id"])
        t = kind.trainer(args_for(kind, t9["out"] / place, t9["driver"], "--resume"))
        assert t.meta["run_id"] in ids and len(t.meta["sessions"]) == 2
        shutil.rmtree(laptops[kind.name])
    assert len(ids) == 2


def refused(code: int, start) -> None:
    with pytest.raises(SystemExit) as e:
        start()
    assert e.value.code == code


def test_a_refused_start_writes_nothing(kind, laptops, t9, tmp_path):
    saved(kind, args_for(kind, t9["out"], t9["driver"]), t9["defenders"])
    before = contents(tmp_path)
    refused(mirror.STALE_EXIT, lambda: kind.trainer(args_for(kind, t9["out"], t9["driver"])))
    assert contents(tmp_path) == before
    (t9["out"] / "main" / "snapshots" / MATE).write_bytes(b"damaged")
    t9["driver"].unlink()
    _, files = mirror.read(laptops[kind.name] / "main")
    files["driver"].write_bytes(b"damaged")
    before = contents(tmp_path)
    resume = args_for(kind, t9["out"], t9["driver"], "--resume")
    refused(mirror.UNVERIFIED_EXIT, lambda: kind.trainer(resume))
    assert contents(tmp_path) == before


@pytest.mark.parametrize(("kind", "other"), list(permutations(KINDS, 2)), ids=lambda k: k.name)
def test_another_versions_run_is_refused_wherever_it_is(kind, other, laptops, t9, tmp_path, capsys):
    saved(other, args_for(other, t9["out"], t9["driver"]), t9["defenders"])
    before = contents(tmp_path)
    resume = args_for(kind, t9["out"], t9["driver"], "--resume")
    refused(mirror.UNVERIFIED_EXIT, lambda: kind.trainer(resume))
    assert contents(tmp_path) == before
    shutil.rmtree(laptops[kind.name])
    shutil.copytree(laptops[other.name], laptops[kind.name])
    elsewhere = args_for(kind, tmp_path / "recovered", t9["driver"], "--resume")
    refused(mirror.UNVERIFIED_EXIT, lambda: kind.trainer(elsewhere))
    why = capsys.readouterr().err
    assert why.count(f"is a run of {other.name}, not of {kind.name}") == 2
    assert not (tmp_path / "recovered" / "main" / "last.npz").exists()


def test_a_checkpoint_with_another_observation_is_refused(kind, laptops, t9, monkeypatch):
    monkeypatch.setattr(kind.trainer, "defenders", t9["defenders"])
    last = old_checkpoint(t9["out"] / "main" / "last.npz", 60)
    with np.load(last) as f:
        arrays = dict(f)
    arrays |= {f"driver/norm/{k}": arrays[f"driver/norm/{k}"][:-3] for k in ("mean", "std")}
    np.savez(last, **arrays)
    before = contents(t9["root"])
    resume = args_for(kind, t9["out"], t9["driver"], "--resume")
    refused(mirror.UNVERIFIED_EXIT, lambda: kind.trainer(resume))
    assert contents(t9["root"]) == before


def damage_array(path: Path, name: str = "pi/w") -> None:
    """Change one byte of an array, leaving the archive's other members as they were."""
    data = bytearray(path.read_bytes())
    with ZipFile(path) as f:
        member = f.getinfo(f"{name}.npy")
    name_size, extra_size = struct.unpack_from("<HH", data, member.header_offset + 26)
    start = member.header_offset + 30 + name_size + extra_size
    data[start + member.compress_size - 1] ^= 1
    path.write_bytes(data)


def rewrite(path: Path) -> None:
    with np.load(path) as f:
        arrays = dict(f)
    np.savez(path, **{k: v if k == "meta" else v + 1 for k, v in arrays.items()})


STATE_DAMAGE = {
    "weights": lambda f: damage_array(f, "driver/pi/w"),
    "input scales": lambda f: damage_array(f, "driver/norm/mean"),
    "whole but not the one saved": rewrite,
}


@pytest.mark.parametrize("damage", STATE_DAMAGE.values(), ids=STATE_DAMAGE.keys())
def test_a_state_whose_arrays_are_not_the_ones_saved_is_refused(
    kind, places, laptops, t9, tmp_path, damage
):
    last = t9["out"] / "main" / "last.npz"
    meta = mirror.read_meta(last)
    damage(last)
    assert mirror.read_meta(last) == meta
    before = contents(tmp_path)
    refused(mirror.UNVERIFIED_EXIT, lambda: places("t9"))
    assert contents(tmp_path) == before
    last.unlink()
    assert places("t9").meta["iteration"] == 40


def damage_entry(path: Path, name: str, field: int, value: int) -> None:
    """Change one byte of a member's entry in the zip directory: 6 is the version needed to read it,
    8 its flags, 10 its compression method."""
    data = bytearray(path.read_bytes())
    entry = data.rfind(f"{name}.npy".encode()) - 46
    assert data[entry : entry + 4] == b"PK\x01\x02"
    data[entry + field] = value
    path.write_bytes(data)


ENTRY_DAMAGE = {
    "an array's zip version": ("driver/pi/w", 6, 99),
    "the meta's compression": ("meta", 10, 99),
    "the meta's encryption": ("meta", 8, 1),
}


@pytest.mark.parametrize("entry", ENTRY_DAMAGE.values(), ids=ENTRY_DAMAGE.keys())
@pytest.mark.parametrize("step", ["resume", "save"])
def test_a_state_with_a_damaged_zip_directory_is_refused(places, t9, tmp_path, step, entry):
    t = places("t9")
    t.meta |= {"iteration": 50, "steps": 500}
    damage_entry(t9["out"] / "main" / "last.npz", *entry)
    before = contents(tmp_path)
    refused(mirror.UNVERIFIED_EXIT, t.save if step == "save" else lambda: places("t9"))
    assert contents(tmp_path) == before


@pytest.fixture
def behind(kind, places, laptops, tmp_path):
    """Puts the laptop copy back to iteration 40, or takes it away."""
    copy = laptops[kind.name] / "main"
    shutil.copytree(copy, tmp_path / "old")

    def go_back(gone: bool) -> None:
        shutil.rmtree(copy)
        if not gone:
            shutil.copytree(tmp_path / "old", copy)

    return go_back


def train_to(t: Trainer2026, iteration: int) -> Path:
    t.meta |= {"iteration": iteration, "steps": iteration * 10}
    mate = t.snapshot()["driver"]
    t.save()
    return mate


@pytest.mark.parametrize("gone", [False, True], ids=["older copy", "no copy"])
@pytest.mark.parametrize("name", ["driver/pi/w", "driver/norm/mean"])
def test_a_damaged_state_that_the_laptop_does_not_have_is_refused(
    places, behind, t9, tmp_path, gone, name
):
    train_to(places("t9"), 60)
    behind(gone)
    damage_array(t9["out"] / "main" / "last.npz", name)
    before = contents(tmp_path)
    refused(mirror.UNVERIFIED_EXIT, lambda: places("t9"))
    assert contents(tmp_path) == before


MATE_DAMAGE = {
    "weights": damage_array,
    "cut short": lambda f: f.write_bytes(f.read_bytes()[:-30]),
    "missing": Path.unlink,
}


@pytest.mark.parametrize("gone", [False, True], ids=["older copy", "no copy"])
@pytest.mark.parametrize(
    "damage", [*MATE_DAMAGE.values(), lambda f: policy(f, 9.0)], ids=[*MATE_DAMAGE, "another's"]
)
def test_a_damaged_snapshot_that_the_laptop_does_not_have_is_refused(
    places, behind, tmp_path, gone, damage
):
    mate = train_to(places("t9"), 60)
    behind(gone)
    assert places("t9").meta["mate"] == {"file": mate.name, "sha256": mirror.sha256(mate)}
    damage(mate)
    before = contents(tmp_path)
    refused(mirror.UNVERIFIED_EXIT, lambda: places("t9"))
    assert contents(tmp_path) == before


@pytest.mark.parametrize("damage", MATE_DAMAGE.values(), ids=MATE_DAMAGE.keys())
def test_a_checkpoint_from_before_snapshot_hashes_still_checks_its_snapshot(
    kind, places, laptops, tmp_path, damage
):
    t = places("t9")
    mate = train_to(t, 60)
    del t.meta["mate"]
    arena_train.Trainer.save(t)
    shutil.rmtree(laptops[kind.name])
    again = places("t9")
    again.save()
    assert mirror.read_meta(again.dir / "last.npz")["mate"]["sha256"] == mirror.sha256(mate)
    arena_train.Trainer.save(t)
    shutil.rmtree(laptops[kind.name])
    damage(mate)
    before = contents(tmp_path)
    refused(mirror.UNVERIFIED_EXIT, lambda: places("t9"))
    assert contents(tmp_path) == before


@pytest.mark.parametrize("role", ["driver", "defender0", "defender1", "mate"])
@pytest.mark.parametrize(
    "damage", [Path.unlink, lambda f: f.write_bytes(b"x")], ids=["gone", "bad"]
)
def test_a_save_that_cannot_verify_a_file_it_needs_leaves_the_checkpoint_alone(
    kind, places, laptops, t9, tmp_path, role, damage
):
    t = places("t9")
    named = {
        "driver": t9["driver"], "defender0": t9["defenders"][0], "defender1": t9["defenders"][1],
        "mate": t9["out"] / "main" / "snapshots" / MATE,
    }  # fmt: skip
    _, kept = mirror.read(laptops[kind.name] / "main")
    for f in (named[role], kept[role]):
        damage(f)
    before = contents(tmp_path)
    t.meta |= {"iteration": 50, "steps": 500}
    refused(mirror.UNVERIFIED_EXIT, t.save)
    assert contents(tmp_path) == before


@pytest.mark.parametrize("damage", MATE_DAMAGE.values(), ids=MATE_DAMAGE.keys())
def test_a_save_after_a_new_snapshot_was_damaged_leaves_the_checkpoint_alone(
    places, tmp_path, damage
):
    t = places("t9")
    t.meta |= {"iteration": 50, "steps": 500}
    damage(t.snapshot()["driver"])
    before = contents(tmp_path)
    refused(mirror.UNVERIFIED_EXIT, t.save)
    assert contents(tmp_path) == before


def test_a_save_puts_back_a_damaged_snapshot_that_the_laptop_has(kind, places, laptops, t9):
    t = places("t9")
    mate = t9["out"] / "main" / "snapshots" / MATE
    good = mate.read_bytes()
    damage_array(mate)
    t.meta |= {"iteration": 50, "steps": 500}
    t.save()
    assert mate.read_bytes() == good
    assert mirror.read(laptops[kind.name] / "main")[0]["meta"]["iteration"] == 50


def test_validation_plays_against_the_defenders_the_run_found(
    kind, places, laptops, t9, monkeypatch
):
    t9["defenders"][0].unlink()
    t = places("t9")
    monkeypatch.setattr(t, "snapshot", lambda: {"driver": Path("x.npz")})
    monkeypatch.setattr(kind.module, "score", lambda stats: 1.0)
    seen = {}
    monkeypatch.setattr(kind.module, "validation_scores", lambda *a, **k: seen.update(k) or {})
    t.validate()
    assert seen["defenders"] == t.defenders
    assert seen["defenders"][0].is_relative_to(laptops[kind.name])


def restored(path: Path) -> None:
    source = policy(path.parent.parent / "source.npz", 5.0)
    mirror.restore(source, mirror.sha256(source), path)


WRITERS = {
    "trainer state": lambda path: arena_train.write_npz(path, {"w": np.ones(3)}),
    "restored": restored,
    "picked driver": lambda path: mirror.copy(policy(path.parent.parent / "s.npz", 5.0), path),
}


@pytest.mark.parametrize("write", WRITERS.values(), ids=WRITERS.keys())
def test_a_file_reaches_the_disk_whole_before_it_replaces_another(tmp_path, monkeypatch, write):
    path = tmp_path / "run" / "last.npz"
    path.parent.mkdir()
    path.write_bytes(b"old")
    steps = []
    fsync, swap = os.fsync, os.replace

    def failing_fsync(fd):
        raise OSError("disk full")

    with monkeypatch.context() as m:
        m.setattr(os, "fsync", failing_fsync)
        with pytest.raises(OSError, match="disk full"):
            write(path)
    with monkeypatch.context() as m:
        m.setattr(mirror, "sha256", lambda p: "not what was written")
        with pytest.raises((OSError, mirror.MirrorError)):
            write(path)
    assert path.read_bytes() == b"old" and list(path.parent.iterdir()) == [path]
    monkeypatch.setattr(os, "fsync", lambda fd: steps.append("fsync") or fsync(fd))
    monkeypatch.setattr(os, "replace", lambda a, b: steps.append("replace") or swap(a, b))
    write(path)
    assert steps == ["fsync", "replace", "fsync"]
    assert path.read_bytes() != b"old" and list(path.parent.iterdir()) == [path]


def test_a_save_that_fails_midway_keeps_both_old_states(places, laptops, t9, tmp_path, monkeypatch):
    t = places("t9")
    before = contents(tmp_path)
    t.meta |= {"iteration": 50, "steps": 500}

    def failing(a, b):
        raise OSError("the T9 went away")

    with monkeypatch.context() as m:
        m.setattr(os, "replace", failing)
        with pytest.raises(OSError, match="went away"):
            t.save()
    assert contents(tmp_path) == before
    t.save()
    assert places("t9").meta["iteration"] == 50


HIDDEN_DRIVE = """
import json, os, sys
hidden = [os.path.realpath(p) for p in json.loads(sys.argv.pop(1))]
home = sys.argv.pop(1)

def hide(event, args):
    if event in ("open", "os.listdir", "os.scandir", "os.mkdir") and isinstance(
        args[0], (str, bytes, os.PathLike)
    ):
        path = os.path.realpath(os.fsdecode(args[0]))
        if any(path == h or path.startswith(h + os.sep) for h in hidden):
            raise FileNotFoundError(f"{path} is on the missing T9")

sys.addaudithook(hide)
import importlib
import numpy as np
from pathlib import Path
from pwrdrive.learned_driving import train_2026

module = importlib.import_module(sys.argv.pop(1))
assert module.LAPTOP.is_relative_to(home)

def report(self):
    self.save()
    self.draw_pool()
    pool = {k: [float(np.array(f.net["w"])[0, 0]) for f in v] for k, v in self.pool.items()}
    used = [str(self.args.driver), *map(str, self.defenders)]
    print(json.dumps({"iteration": self.meta["iteration"], "pool": pool, "used": used,
                      "worlds": sum(self.env.sizes), "sha256": self.resumed["sha256"]}))

train_2026.Trainer2026.run = report
module.main()
"""


def test_with_the_t9_unmounted_the_command_line_resumes_through_its_pool(
    kind, laptops, t9, tmp_path
):
    """The real command, environment included, in a process that can open nothing on the T9 nor in
    the folder that stands for it here."""
    saved(kind, args_for(kind, t9["out"], t9["driver"]), t9["defenders"])
    state = mirror.sha256(t9["out"] / "main" / "last.npz")
    home = tmp_path / "home"
    copy = home / "Library" / "Caches" / f"pwrdrive-{kind.name}"
    shutil.copytree(laptops[kind.name], copy)
    shutil.rmtree(t9["root"])
    command = [
        sys.executable, "-c", HIDDEN_DRIVE, json.dumps(["/Volumes/T9", str(t9["root"])]),
        str(home), kind.module.__name__, "train", "--run", "main", "--resume",
        "--out", str(tmp_path / "recovered"), "--driver", str(t9["driver"]),
        "--worlds", "64", "--threads", "2",
    ]  # fmt: skip
    for _ in range(2):
        done = subprocess.run(
            command, env=os.environ | {"HOME": str(home)}, capture_output=True, text=True,
            timeout=600,
        )  # fmt: skip
        assert done.returncode == 0, done.stderr
        got = json.loads(done.stdout.splitlines()[-1])
        assert got["pool"] == {"driver": [0.5, 3.0], "defender": [1.0, 2.0]}
        assert got["iteration"] == 40 and got["worlds"] == 64
        assert all(Path(f).is_relative_to(copy) for f in got["used"])
        assert got["sha256"] == state
        manifest, _ = mirror.read(copy / "main")
        state = manifest["files"]["state"]["sha256"]
        assert mirror.sha256(tmp_path / "recovered" / "main" / "last.npz") == state
    assert not t9["root"].exists()
