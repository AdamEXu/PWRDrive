# Linux headless-core proof

**Definition-of-done item** (`docs/REQUIREMENTS.md`): *"Headless core proven on a plain
Linux/GPU host."* This is the DESIGN §3.0 purity contract executed on a real Linux
container — not a smoke run, the exact `reset → step → state → record` cycle plus the
§3.1 determinism contract, with **`MUJOCO_GL=disable` and no GL libraries in the image**.

Reproduce with `make linux-proof` (requires a running Docker daemon). It runs
`scripts/linux_proof.sh`, which spins a clean container, installs the project with `uv`,
and runs `scripts/linux_proof.py` + the purity/determinism pytest contracts inside it.
The same payload is the ubuntu `headless-core` job in `.github/workflows/ci.yml`.

## Run of record

- **Date:** 2026-07-05 (UTC)
- **Host:** Apple M3 Max (macOS), Docker Desktop 29.4.0
- **Image:** `python:3.12-slim`, platform `linux/arm64`
- **Image digest:** `python@sha256:423ed6ab25b1921a477529254bfeeabf5855151dc2c3141699a1bfc852199fbf`
- **Container OS:** Debian GNU/Linux 13 (trixie), CPython 3.12.13, aarch64
- **GL libraries in image:** none (`libGL` / `libEGL` / `libOSMesa` / `libGLX` all absent,
  asserted by the script before the proof runs)
- **Result:** PASS

### Trimmed log

```
== PWRDrive Linux headless proof ==
image:    python:3.12-slim (linux/arm64)
digest:   python@sha256:423ed6ab25b1921a477529254bfeeabf5855151dc2c3141699a1bfc852199fbf

--- container: Python 3.12.13, aarch64, PRETTY_NAME="Debian GNU/Linux 13 (trixie)"
--- confirming NO GL libraries present in the image ---
  (none found: libGL/libEGL/libOSMesa/libGLX absent)
--- installing uv ---
--- uv sync (headless deps into /venv; no GL packages) ---
      Built pwrdrive @ file:///work
Installed 27 packages in 269ms
 + mujoco==3.10.0
 + numpy==2.5.1
 + pyarrow==24.0.0
 + pydantic==2.13.4
 + pwrdrive==0.1.0 (from file:///work)
   ... (full dep list omitted)
--- MUJOCO_GL=disable : proof driver ---
PWRDrive Linux headless-core proof (DESIGN §3.0 / §3.1)
python 3.12.13  platform linux
[1/3] reset -> step(500 scripted) -> state -> record
  recorded 500 ticks -> proof.parquet (+events +header)
  header: schema=RECORDING_SCHEMA_V1 seed=7 mujoco=3.10.0
[2/3] headless-purity assertion (no GL/pygame modules imported)
  no display/GL modules imported
[3/3] determinism contract (bit-exact re-simulation)
  500 ticks x2 Sims: bit-exact qpos/qvel + public State
LINUX_HEADLESS_PROOF_OK
--- MUJOCO_GL=disable : purity + determinism pytest contracts ---
....                                                                     [100%]
ALL_LINUX_CHECKS_OK
```

## What this proves

1. The `pwrdrive.core` + `pwrdrive.record` layers install and import on a stock Linux
   Python image with **zero GL system libraries** — nothing in the headless path links a
   display stack.
2. Under `MUJOCO_GL=disable`, the full `Sim` lifecycle runs: `reset(seed)` → 500 scripted
   `step()` control ticks (translate + rotate + intake) → `state()` → a complete Parquet
   recording (tick table + events + header) that reads back with the right schema, seed,
   and row count.
3. No `pygame` / `glfw` / `OpenGL` / EGL / OSMesa **module** is imported during the cycle
   (asserted in-process). MuJoCo's Python wheel ships the `glfw`/`pyopengl` *wrappers* as
   transitive deps, but they are never imported on the headless path and no underlying GL
   *library* exists in the image to back them — which is exactly the boundary DESIGN §3.0
   draws (the GL boundary is inside the mujoco package, so this is proven by execution,
   not by an import-graph lint alone).
4. The §3.1 determinism contract holds on Linux: two `Sim`s fed identical scripted controls
   produce bit-exact `qpos`/`qvel` trajectories and public `State` for 500 ticks.

## Notes

- `python:3.12-slim` is used (not full `python:3.12`) precisely because it is the leaner,
  GL-free base — if the core needed a display stack, it would fail here.
- The proof is `arm64` to match this machine's Docker platform; the CI ubuntu job runs the
  identical payload on `linux/amd64` GitHub runners. The determinism guarantee is
  same-machine (§3.1), so cross-arch bit-equality is explicitly *not* claimed — each host
  is internally bit-exact.
