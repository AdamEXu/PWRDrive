# PR: fix/relay-loop-and-peer-deadlock — bounded peer I/O, fresh reconnect state, single-hop relay

**Repo:** `autobahn` (Rust node, `~/Developer/FIR/lib/autobahn`) &nbsp;
**Branch:** `fix/relay-loop-and-peer-deadlock` (3 commits on top of `b27367d`, upstream HEAD)

These are the mesh fixes developed live on 2026-07-06 while the PWRDrive
perception emulation's 3-node mesh (pi-main + 2 camera Pis) was deadlocking;
they have been running deployed on the emulated fleet since. This branch
organizes the working-tree changes into reviewable commits. **Port to the real
robot Pis before competition** — the trigger conditions are trivially reachable
in a match (see below).

## Problem (as observed live, not hypothesized)

1. **Mesh-wide deadlock under backpressure.** Peer sends are awaited *inline*
   from client read loops (`handle_publish → send_to_peers`,
   `handle_subscribe → update_peers_self_state`) while holding the peer's write
   lock, with **no timeout**; `Peer::ensure_connection` also awaited the initial
   ServerState unbounded and could `.expect()`-panic, killing the reconnect loop
   task permanently. One subscriber slower than the video rate for a few seconds
   fills a peer link → the lock is held forever → every client read loop wedges →
   the node stops answering WebSocket Pings → **every well-behaved client dies
   metronomically ~50 s after connect** (websockets keepalive: 20 s ping + 20 s
   pong timeout + 10 s close) and re-wedges on resubscribe, while publishers
   (april-server) block forever in `send()`. Observed: all three nodes frozen,
   MBs stuck in Send-Q/Recv-Q on every peer link, 0 tags published with the
   camera loops alive.
2. **Reconnect churn spiral.** The ensure loop holds a peer's write lock across
   connect+handshake while `send_to_peers` waits on the same lock, so one
   reconnecting link collapsed healthy-link throughput into permanent flapping
   (~0.7 reconnects/s, ~100 relayed msgs/s dropped, half-dead inbound sockets
   accumulating toward fd exhaustion). After a reconnect, the peer's topic view
   was also stale in both directions (topics accumulated instead of replaced;
   our ServerState not re-pushed) — silent relay breakage.
3. **Relay loop.** `handle_publish` relayed raw PUBLISH bytes; the receiving
   node re-relayed them. Any topic with subscribers on ≥2 nodes (dashboard +
   any local consumer is enough) ping-ponged forever — measured **~4000 msgs/s
   of amplification from a single 20 fps video topic** — saturating the peer
   links; the likely original wedge trigger for (1).

Full narrative + field impact chain: PWRDrive `docs/perception_plan.md` §7
("Autobahn node patched (2026-07-06)"). Downstream effect during a match: the
robot silently loses vision corrections entirely (0 tags published) while
everything *looks* alive; pose drifts on raw odometry until power-cycle.

## Fix (3 commits)

1. **`server: bound all peer I/O; never block or panic on the message path`**
   — `send_raw` 1 s timeout, drop-connection-on-timeout (never block the bus;
   the 1 s ensure loop reconnects with empty buffers); no inline reconnect on
   the hot path; 2 s connect + 2 s handshake bounds and no `.expect()` in
   `ensure_connection`; `close_websock` drops the sink instead of awaiting a
   graceful close on an already-stuck link; `send_to_peers` uses `try_write`
   and skips busy peers (relay traffic is drop-eligible by design); no
   `block_on` inside the runtime; `handle_client` doesn't panic on a vanished
   client.
2. **`server: keep peer topic state fresh across reconnects`** —
   `ensure_connections` now pushes this node's current ServerState on every
   link that transitions to connected; peer topics are replaced (not
   accumulated) from the fresh handshake.
3. **`server: relay publishes as single-hop SERVER_FORWARD to kill relay
   loops`** — peer relay wraps publishes in SERVER_FORWARD, delivered to local
   subscribers only and never re-relayed. Single-hop is *correct* for the
   fleet's full-mesh topology; **chained topologies are no longer transitively
   forwarded, by design** (the old transitive behavior had no TTL/origin
   tracking and was the loop). `handle_server_forward` decoding no longer
   panics the peer-link task on malformed input.

## Test evidence

`cargo test`: **62 passed, 0 failed** (45 unit + 17 integration), verified fresh
at each of the three commits (each commit builds and passes independently).
One integration test rewritten with the semantics change:
`test_forwarding_is_transitive_across_peers` →
`test_forwarded_publishes_are_single_hop_and_loop_free` (exactly one delivery
per subscriber with subscribers on both nodes — the loop trigger — and no
two-hop delivery). New unit coverage for the self-state push on reconnect and
for send_raw's no-inline-reconnect behavior.

Live soak evidence (emulated fleet, 2026-07-06→07): 3-node mesh with 4×20 fps
video + tag + odometry topics, dashboard subscribers attaching/detaching; no
wedge, no reconnect churn, no fd growth (was: deadlock within minutes of a slow
subscriber attaching). See perception_plan §7 and scratchpad
`proof_stability*.log` / `mesh_test.py` runs.

## Before/after evidence — *pending stack availability*

The sim/VM stack is owned by a concurrent latency-bisect session. Once free,
the wedge repro + stability proof:

```bash
SD=/private/tmp/claude-501/-Users-adam-Developer-FIR-src-PWRDrive/1e0bc66b-decb-4d6b-9d5d-a93e3b8dee68/scratchpad
# deploy the branch build to the VMs, then:
uv run python "$SD/mesh_test.py"            # relay-loop repro (subs on 2 nodes)
uv run python "$SD/proof_stability.py"      # slow-subscriber soak; watch Send-Q + reconnects/s
uv run python "$SD/accept.py"               # end-to-end acceptance through the mesh
```

## Rollout notes

- Deploy to **all three** robot Pis together (mixed old/new nodes will
  interoperate — SERVER_FORWARD is an existing message type — but only a full
  rollout removes the loop, since one old node still re-relays raw PUBLISH).
- If any deployment ever chains nodes instead of full-meshing them, topics
  needed across two hops must get a direct peer link; transitive forwarding is
  intentionally gone.
- Recommended follow-up hardening (not in this PR): per-connection writer task
  (mpsc) so client read loops never await relay I/O at all.
