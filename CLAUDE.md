# PWRDrive

See `README.md` for what this project is and does. This file is only about *how* to work in it. Do not duplicate project description here.

## Tooling

- **Package manager is `uv`. Never use `pip`, `python -m venv`, or a bare `python`.**
  - Run: `uv run main.py` (or `uv run python -m <module>`)
  - Add a dep: `uv add <pkg>` (dev dep: `uv add --dev <pkg>`)
  - Sync env: `uv sync`
  - One-off tool: `uvx <tool>`
- Python **3.12.x** — pinned to the 3.12 series (`requires-python = ">=3.12,<3.13"` in `pyproject.toml`, `.python-version` = `3.12`). Do not use 3.11 or 3.13+.

## File deletion

Files/dirs under 500MB: use `/usr/bin/trash`, not `rm`. Large regenerable files (build outputs, caches): `rm` is fine — don't hoard "just in case" backups of huge files. Ask when unsure.
