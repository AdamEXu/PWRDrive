"""Who drives with `--fsd` and on which config, and what must not be in the repository."""

import hashlib
import os
import subprocess
import sys

import numpy as np
import pytest

from pwrdrive.app import cli
from pwrdrive.config import load_config
from pwrdrive.fsd import v4_files

CONFIGS = cli._REPO_ROOT / "configs"
BLAS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
HAND = ["--strategist", "handwritten"]


@pytest.fixture
def files(tmp_path, monkeypatch):
    """A folder with files that pass for the tested ones."""
    for name in v4_files.FILES:
        (tmp_path / name).write_bytes(name.encode())
        monkeypatch.setitem(v4_files.FILES, name, hashlib.sha256(name.encode()).hexdigest())
    monkeypatch.setattr(v4_files, "V4_FILES", tmp_path)
    return tmp_path


@pytest.fixture
def started(monkeypatch):
    """What `run_windowed` is called with for a command line."""

    def start(*args):
        calls = []
        monkeypatch.setattr(cli, "run_windowed", lambda config, **k: calls.append((config, k)))
        assert cli.main(["run", *map(str, args)]) == 0
        ((config, k),) = calls
        return config, k

    return start


@pytest.mark.parametrize(
    "args",
    [
        ["--strategist", "v4"],
        HAND,
        ["--strategist-files", "x"],
        ["--fsd", "--strategist", "planner"],
        ["--fsd", *HAND, "--strategist-files", "x"],
    ],
)
def test_options_that_do_not_go_together_are_refused(args):
    with pytest.raises(SystemExit):
        cli.main(["run", *args])


@pytest.mark.parametrize(
    ("args", "version"),
    [([], "v4.1"), (["--strategist", "v4"], "v4.1"), (["--strategist", "v4.0"], "v4.0")],
)
def test_self_driving_alone_is_v4_with_what_it_was_tested_with(files, started, args, version):
    config, k = started("--fsd", *args)
    assert config == load_config(CONFIGS / "battleroom-v4.toml")
    assert k["strategist"] == files and k["auto_start"] and k["fsd_from_start"]
    assert k["strategist_version"] == version


def test_the_planner_asked_for_has_its_own_config(files, started):
    config, k = started("--fsd", *HAND)
    assert config == load_config(CONFIGS / "fsd.toml")
    assert k["strategist"] is None and k["auto_start"]


@pytest.mark.parametrize("spoil", ["missing", "other"])
def test_without_the_tested_files_the_config_is_the_planners(files, started, spoil):
    if spoil == "missing":
        (files / "driver.npz").unlink()
    else:
        (files / "policy.npz").write_bytes(b"something else")
    config, k = started("--fsd")
    assert config == load_config(CONFIGS / "fsd.toml")
    assert k["strategist"] == files and k["auto_start"]


@pytest.mark.parametrize("args", [[], HAND])
def test_a_config_that_was_given_is_used_as_written(files, started, args):
    path = CONFIGS / "battleroom-boxes.toml"
    config, k = started("--fsd", "--config", path, *args)
    assert config == load_config(path)
    assert not k["auto_start"] and not k["fsd_from_start"]
    assert k["strategist"] == (None if args else files)


def test_without_self_driving_nothing_is_chosen(files, started):
    config, k = started()
    assert config == load_config(None)
    assert k["strategist"] is None and not k["auto_start"] and not k["fsd_from_start"]


@pytest.mark.parametrize(
    ("args", "drives"),
    [
        (["run", "--fsd"], True),
        (["run", "--fs", "--flightstick"], True),
        (["run", "--fsd", "--strategist=v4"], True),
        (["run", "--fsd", "--strategist", "v4.0"], True),
        (["run", "--flightstick", "--dash"], False),
        (["run", "--fsd", *HAND], False),
        (["run", "--fsd", "--strategist=handwritten"], False),
        (["run", "--fsd", "--strategist-files", "/nowhere"], False),
        (["run", "--fsd", "--strategist"], False),
    ],
)
def test_who_drives_is_known_from_the_command_line(files, args, drives):
    assert v4_files.v4_drives(args) is drives


@pytest.mark.parametrize(("args", "threads"), [(["--fsd"], "1"), (["--fsd", *HAND], None)])
def test_one_blas_thread_is_set_before_numpy_and_only_for_v4(tmp_path, args, threads):
    code = f"""
import hashlib, os, sys
from pathlib import Path
from pwrdrive.fsd import v4_files
assert "numpy" not in sys.modules
folder = Path({str(tmp_path)!r})
for name in v4_files.FILES:
    (folder / name).write_bytes(b"x")
    v4_files.FILES[name] = hashlib.sha256(b"x").hexdigest()
v4_files.V4_FILES = folder
real = v4_files.one_blas_thread
def seen():
    assert "numpy" not in sys.modules
    real()
v4_files.one_blas_thread = seen
sys.argv = ["pwrdrive", "run", *{args!r}]
import pwrdrive.app.cli
assert "numpy" in sys.modules
assert [os.environ.get(k) for k in {BLAS!r}] == [{threads!r}] * 3
"""
    env = {k: v for k, v in os.environ.items() if k not in BLAS}
    subprocess.run([sys.executable, "-c", code], check=True, cwd=cli._REPO_ROOT, env=env)


def test_no_weights_are_in_the_repository():
    tracked = subprocess.run(["git", "ls-files", "*.npz"], cwd=cli._REPO_ROOT, text=True,
                             capture_output=True, check=True).stdout.split()  # fmt: skip
    for name in tracked:
        with np.load(cli._REPO_ROOT / name, allow_pickle=False) as f:
            assert not [k for k in f.files if k.startswith(("pi/", "norm/"))], name
