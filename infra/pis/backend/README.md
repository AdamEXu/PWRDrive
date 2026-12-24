# Wave B — real B.L.I.T.Z backend on the emulated Pis

This is the deploy/regen/restart runbook for the team's **real** perception backend
running inside the three Multipass VMs, supervised by the team's **real** B.L.I.T.Z
watchdog. It replicates, on Ubuntu 26.04 ARM64, the exact userland recipe that
`BlitzImageModifier` bakes into a flashed Raspberry Pi image — so april-server and
pos-extrapolator run **unmodified**, launched **the way they are on the field**.

See `docs/perception_plan.md` §3/§4/§7 for the architecture and the divergence ledger.

## What runs where

| VM        | system name    | autobahn node | watchdog (startup.service) | backend process spawned |
|-----------|----------------|---------------|----------------------------|-------------------------|
| `pi-main` | `pi-main`      | :8080         | Flask :5000, mDNS :9999    | `position-extrapolator` |
| `pi-cam1` | `agatha-king`  | :8080         | Flask :5000, mDNS :9999    | `april-server`          |
| `pi-cam2` | `tynan`        | :8080         | Flask :5000, mDNS :9999    | `april-server`          |

- IPs: pi-main `192.168.252.2`, pi-cam1 `192.168.252.3`, pi-cam2 `192.168.252.4`.
- Everything installs under `/opt/blitz/B.L.I.T.Z`; the backend venv is
  `/opt/blitz/B.L.I.T.Z/.venv` (uv-managed **Python 3.12.13**).

## The real mechanism (mined from BlitzImageModifier + B.L.I.T.Z)

1. **B.L.I.T.Z** (`github.com/PinewoodRobotics/B.L.I.T.Z`, **pinned commit
   `278355a`** — "fix discovery not working after startup", 2026-02-17) is the
   watchdog + deployment framework. Installed at `/opt/blitz/B.L.I.T.Z`. Its
   `scripts/startup.service` runs `make watchdog` → `watchdog/main.py`.
   > **Why pinned, not HEAD (`8dbcbb4`, 2026-05-22):** B.L.I.T.Z HEAD restructured
   > the watchdog process-launch API (old `get_modules()→_RunnableModule` +
   > `--config-file-path` arg injection → `RunnableModule.get_run_command()+flags`
   > / `BlitzNetworkDeployer`), which our pinned `2026Rebuilt` backend `deploy.py`
   > does not implement — adopting HEAD would break process launch without a
   > lockstep backend bump. The watchdog HTTP contract (below) is unchanged in
   > HEAD, so the pin costs no behavioral fidelity. `deploy_blitz.sh` enforces the
   > pin via `BLITZ_PIN`; see `docs/perception_plan.md` §7 for the full ledger.
2. The **watchdog** is a Flask server (`:5000`) that:
   - advertises mDNS-SD `_watchdog._udp` (port 9999) with autobahn/watchdog ports,
   - on **POST `/set/config`** writes the base64 blob to `config/config.b64`,
   - on **POST `/set/processes`** spawns each named process via
     `watchdog/process_starter.py`, injecting
     `--config-file-path config/config.b64 --name-file-path system_data/name.txt
     --basic-system-config-file-path system_data/basic_system_config.json`.
3. The **real backend** (`2026Rebuilt/src/backend`) is rsynced OVER
   `/opt/blitz/B.L.I.T.Z/backend` (B.L.I.T.Z ships only a stub `backend/deploy.py`
   that returns no modules; the real `get_modules()` = april-server + pos-extrapolator
   comes from 2026Rebuilt, exactly as the robot's `make deploy-backend` delivers it).
4. **Autobahn** node runs per VM as its own `autobahn.service` (see `infra/pis/autobahn`).

## Byte-identical config (no sim overlay)

The Thrift config blob is the **real robot's blob, unmodified**. The camera config pins
`camera_path` to `/dev/usb_camN`. A Blitz-style udev rule
(`99-blitz-usbcam-loopback.rules`) symlinks each sim v4l2loopback device (matched on
its `ATTR{name}`/card_label) to the same path:

| VM (system name)      | camera      | config camera_path | udev symlink → loopback |
|-----------------------|-------------|--------------------|-------------------------|
| pi-cam1 (agatha-king) | front_left  | `/dev/usb_cam1`    | usb_cam1 → video10      |
| pi-cam1 (agatha-king) | rear_left   | `/dev/usb_cam3`    | usb_cam3 → video11      |
| pi-cam2 (tynan)       | front_right | `/dev/usb_cam1`    | usb_cam1 → video10      |
| pi-cam2 (tynan)       | rear_right  | `/dev/usb_cam4`    | usb_cam4 → video11      |

`basic_system_config.json` is B.L.I.T.Z's own committed file verbatim (autobahn
`localhost:8080`, watchdog `0.0.0.0:5000`, `config_path: config/config.b64`,
`process_memory_file: config/processes.json`).

## Deploy from scratch

Prereq (host, once): the team repo's generated code must be fresh, and a codegen venv
must exist for the config generator's overlay fallback:

```bash
cd ~/Developer/FIR/src/2026Rebuilt
uv venv --python 3.12 .venv-codegen
uv pip install --python .venv-codegen/bin/python "protobuf>=7.34.1" thrift fix-protobuf-imports
# regenerate proto + thrift (thrift schema drifts; proto gencode needs protobuf>=7.34.1):
protoc -I=src/proto --python_out=src/backend/generated/proto/python \
       --pyi_out=src/backend/generated/proto/python $(find src/proto -name '*.proto')
.venv-codegen/bin/fix-protobuf-imports src/backend/generated/proto/python
thrift -r --gen py:type_hints,enum,package_prefix=backend.generated.thrift. \
       -I ThriftTsConfig/schema -out src/backend/generated/thrift ThriftTsConfig/schema/config.thrift
```

Then, from the PWRDrive repo root:

```bash
make pis-autobahn   # build autobahn (inside pi-main) + deploy node+unit to all VMs
make pis-blitz      # install B.L.I.T.Z + watchdog + real backend + venv + udev rules
# start the watchdog on each VM (deploy_blitz enables it; restart to be sure):
for vm in pi-main pi-cam1 pi-cam2; do multipass exec $vm -- sudo systemctl restart startup.service; done
make pis-config     # regen byte-identical blob, POST /set/config + /set/processes
make pis-status     # verify
```

`make pis-deploy` runs autobahn + blitz; follow with `make pis-config`.

## Acceptance bar (run after ANY deploy/config/provision change AND after a VM reboot)

`pis-status` green is **necessary, not sufficient** — an april-server retries
"waiting for camera" forever while RUNNING. The 2026-07-06 regression (quoted
`card_label` in modprobe.d → mangled loopback names → no `/dev/usb_camN` udev
symlinks → all four cameras dead, EKF off-field on odometry alone) passed every
service-level check. The bar is end-to-end, at the ORIGINAL numbers:

1. **Devices, not services:** on each cam VM `cat
   /sys/class/video4linux/video1{0,1}/name` shows the bare camera names (no stray
   quotes) and `ls /dev/usb_cam*` shows both symlinks. Re-check **after a reboot**
   — the boot path (modprobe.d + v4l2loopback-load.service) is different code from
   provision-time modprobe and has broken independently twice.
2. **Camera open:** april-server journals show no repeating `Waiting for camera
   to connect` once a sim session is feeding.
3. **Tags:** headless scripted session (`uv run pwrdrive run --perception
   --headless --frames 3000`) sustains **tags/s ≈ 30-80** while driving
   tag-visible areas (brief dips to ~25 when facing away are normal; 5-19 is not).
4. **Pose:** extrapolator vs `Global/TruePose` **p50 ≤ 0.15 m** (measured
   baseline 4-10 cm), pose always inside the 17.548 × 8.069 m field.
5. **Video, both paths:** `camera/<name>/video` delivers **≥ 15 fps** subscribed
   at the LOCAL cam-VM node *and* at the pi-main relay (measured 19.8 fps), and a
   decoded frame is non-black.

## Regenerate + redeliver config only

```bash
make pis-config              # regen blob, POST to all watchdogs (restarts processes)
# or, without regenerating:
bash infra/pis/config/set_config_and_start.sh nogen
```

The generator: `infra/pis/config/gen_config.py` (byte-identical by default;
`--overlay` rewrites camera_path to raw `/dev/videoN` as a fallback).

## Restart / control

```bash
# restart a VM's whole backend (watchdog + children):
multipass exec pi-main -- sudo systemctl restart startup.service

# restart just the processes (re-POST): 
bash infra/pis/config/set_config_and_start.sh nogen

# stop all processes on a VM (real watchdog route):
curl -X POST http://192.168.252.2:5000/stop/all/processes

# autobahn node:
multipass exec pi-main -- sudo systemctl restart autobahn.service
```

## Tailing logs (journald)

The watchdog runs under `startup.service`; the backend processes are its children, so
**their stdout is captured in the same journal**:

```bash
multipass exec pi-main -- journalctl -u startup.service -f      # watchdog + pos-extrapolator
multipass exec pi-cam1 -- journalctl -u startup.service -f      # watchdog + april-server
multipass exec pi-main -- journalctl -u autobahn -f            # autobahn node
```

(Child **stderr** is piped to the watchdog via `subprocess.PIPE`; cscore camera
warnings show there. To see raw cscore chatter, run the module by hand — see below.)

## Manual (foreground) smoke, bypassing the watchdog

Useful to surface import/env errors fast:

```bash
multipass exec pi-main -- bash -lc '
  cd /opt/blitz/B.L.I.T.Z && export PYTHONPATH=/opt/blitz/B.L.I.T.Z
  .venv/bin/python -u backend/python/pos_extrapolator/main.py \
    --config-file-path config/config.b64 --name-file-path system_data/name.txt \
    --basic-system-config-file-path system_data/basic_system_config.json'
```

## Python env details

- **uv-managed CPython 3.12.13** at `/opt/blitz/B.L.I.T.Z/.venv` (image uses pyenv
  3.12.6 — same 3.12 series; system Python on the VMs is 3.14, which has no wheels for
  robotpy-cscore/pyapriltags, so 3.12 is mandatory).
- Runtime deps: `infra/pis/backend/requirements.txt` (robotpy-cscore, pyapriltags,
  opencv-python-headless, filterpy, scipy, numpy, protobuf≥7.34.1, autobahn_client,
  thrift, pydantic, netifaces, peewee, psutil, colorama). Watchdog adds flask,
  zeroconf, grpcio-tools, mypy-protobuf.
- All resolve as prebuilt aarch64 manylinux wheels from PyPI — no raspbian find-links,
  no apt-level native deps needed. `robotpy-cscore==2026.2.2`, `pyapriltags==3.4.3.1`.
- **`pycolmap` omitted:** it's a team requirement but only imported by
  `pos_extrapolator/util/tag_math.py`, which is referenced solely by unit tests — never
  by the april-server / pos-extrapolator runtime path. It also has no aarch64/cp312
  wheel on PyPI. Divergence noted in perception_plan.md §7.

## Fallback: the pi-shim (no watchdog)

`infra/pis/shim/` holds `pos-extrapolator.service` / `april-server.service` that launch
the processes directly (same args the watchdog injects), for when the watchdog path is
unavailable. They are **disabled** in the real deploy. To use the fallback instead:

```bash
for vm in pi-main pi-cam1 pi-cam2; do multipass exec $vm -- sudo systemctl disable --now startup.service; done
bash infra/pis/backend/deploy.sh   # builds standalone backend + venv for the shim
bash infra/pis/config/push.sh      # copies config files onto disk (overlay blob)
bash infra/pis/shim/deploy.sh      # enables the shim units
```

## Divergence notes (for the §7 ledger)

- **Watchdog divergence: DELETED.** The real B.L.I.T.Z watchdog supervises the
  processes and injects the args, exactly as on a flashed Pi.
- **Config overlay divergence: DELETED.** udev symlinks make the deployed blob
  byte-identical to the real robot's `npm run config` output.
- Environment: Ubuntu 26.04 (not raspios Bookworm); userland recipe replicated, image
  not flashed/QEMU-booted (rationale in perception_plan.md §3).
- Python 3.12.13 (uv) vs image's pyenv 3.12.6 — same series.
- `pycolmap` omitted (test-only, no aarch64/cp312 wheel).
- Autobahn mesh uses **static peer lists** (`others=` in each node's config.toml) in
  addition to mDNS, because multicast between Multipass VMs is unreliable; see
  `infra/pis/autobahn/README.md`.
