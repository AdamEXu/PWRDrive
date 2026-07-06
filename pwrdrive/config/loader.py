"""TOML config loader (DESIGN §7). Defaults live in models.py; TOML overrides
selectively. Field paths resolve relative to the config file's directory."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

from pwrdrive.config.models import Config

_REPO_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path | None = None) -> Config:
    """Load and validate a config.

    With no path, returns the all-defaults config. With a path, parses the TOML and
    overlays it on the defaults (pydantic validation, unknown keys rejected).
    """
    if path is None:
        return Config()

    path = Path(path)
    with path.open("rb") as fh:
        raw: dict[str, Any] = tomllib.load(fh)

    # Resolve a relative field_file against the config file's directory, then the repo.
    if "field_file" in raw:
        ff = Path(raw["field_file"])
        if not ff.is_absolute():
            candidate = (path.parent / ff).resolve()
            if not candidate.exists():
                candidate = (_REPO_ROOT / ff).resolve()
            raw["field_file"] = candidate

    return Config.model_validate(raw)


def render_meshes_explicit(path: str | Path | None) -> bool:
    """Whether the config at ``path`` explicitly set ``[render].meshes``.

    Used by the app's mesh auto-detect (cli.py): an explicit value — true OR false — must
    win over the build-cache auto-detect, so the app needs to distinguish "user asked for
    primitives" from "user said nothing, fall back to auto". Returns False for no path
    (all-defaults) or a config that never mentions the key."""
    if path is None:
        return False
    with Path(path).open("rb") as fh:
        raw: dict[str, Any] = tomllib.load(fh)
    render = raw.get("render")
    return isinstance(render, dict) and "meshes" in render
