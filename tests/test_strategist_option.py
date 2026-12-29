"""What `--strategist` asks for, and what must not be in the repository."""

import subprocess

import numpy as np
import pytest

from pwrdrive.app import cli


@pytest.mark.parametrize("args", [["--strategist", "v4"], ["--fsd", "--strategist-files", "x"]])
def test_the_option_needs_self_driving(args):
    with pytest.raises(SystemExit):
        cli.main(["run", *args])


def test_no_weights_are_in_the_repository():
    tracked = subprocess.run(["git", "ls-files", "*.npz"], cwd=cli._REPO_ROOT, text=True,
                             capture_output=True, check=True).stdout.split()  # fmt: skip
    for name in tracked:
        with np.load(cli._REPO_ROOT / name, allow_pickle=False) as f:
            assert not [k for k in f.files if k.startswith(("pi/", "norm/"))], name
