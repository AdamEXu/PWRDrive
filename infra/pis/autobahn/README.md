# Autobahn node (per VM)

One Autobahn (`~/Developer/FIR/lib/autobahn`, Rust) pub/sub node runs on each VM as
`autobahn.service`, exactly as one runs per computer on the real Pi fleet. Backend
processes and the watchdog connect to it as clients on `localhost:8080`; host
processes connect to pi-main's node (the roboRIO's role).

## Build & deploy

The ARM64 binary is **built inside pi-main** (rustup stable + `protobuf-compiler` for
`build.rs`; `cargo build --release`, ~40 s). `deploy.sh` pulls that binary and pushes
it + the per-VM config + the systemd unit to all VMs:

```bash
bash infra/pis/autobahn/deploy.sh        # deploy existing binary
bash infra/pis/autobahn/deploy.sh build  # rebuild inside pi-main first
```

- Port **8080** (autobahn convention: `config.toml`/`test_config.toml` in the autobahn
  repo; the robot falls back to `RaspberryPiConstants.DEFAULT_PORT_AUTOB` = 8080; the
  team's `basic_system_config.json` uses `localhost:8080`).
- Binary at `/opt/blitz/autobahn/autobahn`; config at `/opt/blitz/autobahn/config.toml`;
  unit `autobahn.service` (`Restart=on-failure`).

## Mesh: static peers + mDNS

Each node runs mDNS-SD discovery (`_autobahn._udp.local.`) **and** a static peer list
(`others = [...]` in its `config.pi-*.toml`). Multicast between Multipass VMs on the
vmnet bridge is unreliable, so we pin the other two VMs' node addresses explicitly;
mDNS also works here in practice but static peers guarantee the mesh. Each node's
`others` lists the OTHER two VMs:

| node    | self          | static peers                   |
|---------|---------------|--------------------------------|
| pi-main | 0.0.0.0:8080  | 192.168.252.3, 192.168.252.4   |
| pi-cam1 | 0.0.0.0:8080  | 192.168.252.2, 192.168.252.4   |
| pi-cam2 | 0.0.0.0:8080  | 192.168.252.2, 192.168.252.3   |

Verify the mesh (each node should report 2 peers):

```bash
multipass exec pi-main -- journalctl -u autobahn -n 1 | grep -oE 'peers: \[.*\]'
```

`log_level = "Info"` logs the peer set once per second — useful for debugging, noisy in
journald. Set to `"Warn"` in the config.pi-*.toml files to quiet it.

## Client library

The Python `autobahn_client` (PyPI `autobahn-client==0.1.4`, bundled proto, WebSocket
transport) is wire-compatible with this Rust server for publish/subscribe: enum values
0–4 (SERVER_STATE/SERVER_FORWARD/PUBLISH/SUBSCRIBE/UNSUBSCRIBE) match. (The client's
type-5 is HEARTBEAT vs the server's SERVER_STATS, but that only affects an unused
keepalive path — verified by a live host→cam1→pi-main cross-VM publish/subscribe test.)

### Load-bearing client patch (`PWRDrive patch 2026-07-06`)

The pristine `autobahn-client==0.1.4` is hardened by `autobahn_client_pwrdrive.patch`
(strong ref to the reconnect task; `publish()` drops-and-reconnects on
`ConnectionClosed` instead of raising into publisher loops — see
`docs/perception_plan.md` §7). Apply it idempotently with `patch_client.sh`:

```bash
for vm in pi-main pi-cam1 pi-cam2; do bash infra/pis/autobahn/patch_client.sh "$vm"; done
bash infra/pis/autobahn/patch_client.sh --host          # the host venv too
```

Any venv rebuild wipes it, so `deploy_blitz.sh` re-runs `patch_client.sh` after the
`uv pip install`. Verify it survived a redeploy by grepping the marker:
`grep -l 'PWRDrive patch 2026-07-06' <venv>/lib/python3.12/site-packages/autobahn_client/client.py`.
