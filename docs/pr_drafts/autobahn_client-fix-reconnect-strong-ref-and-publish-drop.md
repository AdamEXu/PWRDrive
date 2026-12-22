# PR: fix/reconnect-strong-ref-and-publish-drop — client survives transport drops

**Repo:** `godbrigero/autobahn_client` (canonical source of the PyPI
`autobahn-client` package; local clone at
`~/Developer/FIR/src/2026Rebuilt/lib/vendor/autobahn_client`, also consumed via
`build-config.ini` at `~/Developer/FIR/examples/4765/build-config.ini`) &nbsp;
**Branch:** `fix/reconnect-strong-ref-and-publish-drop` (1 commit on top of
`origin/main` = `55dadf7`, the 0.1.4 release source).

Note: the local clone's `main` was 3 commits behind `origin/main` (still 0.1.2);
the branch is based on origin/main so it applies to the actual 0.1.4 source that
PyPI ships and the Pis install. The `main` checkout was left untouched.

## Problem

Two client-side reliability bugs, found while debugging the 4765 pi-mesh
deadlock in the PWRDrive perception emulation (2026-07-06). Both were already
hand-patched into the robot/VM venvs (marker `PWRDrive patch 2026-07-06`,
reproducible via PWRDrive `infra/pis/autobahn/autobahn_client_pwrdrive.patch` +
`patch_client.sh`, wired into `deploy_blitz.sh`); this PR upstreams them so a
plain `pip install autobahn-client` is safe and the venv re-patch step can
eventually be retired.

1. **Reconnect task can be garbage collected.** `begin()` discarded the result
   of `asyncio.create_task(self._maintain_connection())`. The event loop keeps
   only *weak* references to tasks (documented asyncio hazard), so the
   maintenance task — which owns reconnection *and* the keepalive ping — can be
   GC'd mid-flight. Symptom: a client that silently never reconnects and never
   pings; on the field this is a pi process that needs a restart to come back.
2. **`publish()` raises into publisher loops.** If the transport dropped
   mid-send, `publish()` propagated `websockets.exceptions.ConnectionClosed`
   into the caller, killing well-behaved publisher tasks (observed: the
   april-server publishers dying ~50 s into a mesh wedge and never publishing
   again even after the mesh recovered). The library already *drops* publishes
   when not connected — a failed send is the same situation one packet later.

Field impact: either bug converts a transient (<1 s) server hiccup into a
permanent loss of that Pi's tag stream until someone power-cycles. Evidence
chain: PWRDrive `docs/perception_plan.md` §7.

## Fix (1 commit)

- `begin()` stores the task: `self._maintain_task = asyncio.create_task(...)`,
  initialized as `None` in `__init__` (mirrors `listener_task`).
- `publish()` catches `ConnectionClosed`, logs a warning (same wording as the
  existing not-connected drop path), marks the transport disconnected via
  `_set_connected(False)`, and returns — `_maintain_connection` then reconnects
  and resubscribes. `reconnect=False` semantics unchanged (still raises
  `ConnectionError` when not connected).

This is the exact patch that has been running on the emulated fleet since
2026-07-06, plus the `_maintain_task = None` attribute initialization.

## Test evidence

New `src/test/python/test_reconnect_hardening.py` (3 tests, all passing):
publish swallows `ConnectionClosed` + marks disconnected + subsequent publishes
drop cleanly; `reconnect=False` still raises; `begin()` holds a strong,
still-running task reference.

Pre-existing suite status on **unpatched** `origin/main`, unchanged by this PR:
`test_heartbeat.py` (2 tests) already fails (they mock the websocket without
setting the 0.1.4 `_connected` flag), and `test_time.py` requires a live
autobahn server (benchmark harness, fails/errors without one).

## Before/after evidence — *pending stack availability*

Behavior-level proof on the emulated fleet once the concurrent latency-bisect
session releases the stack: install this branch into a VM venv (in place of the
`patch_client.sh` step), bounce the mesh mid-session, and confirm publishers
resume:

```bash
SD=/private/tmp/claude-501/-Users-adam-Developer-FIR-src-PWRDrive/1e0bc66b-decb-4d6b-9d5d-a93e3b8dee68/scratchpad
uv run python "$SD/proof_stability.py"   # kills/restarts the node mid-stream; tags/s must recover
uv run python "$SD/accept.py"            # end-to-end acceptance
```

## Rollout notes

- Bump to 0.1.5 and publish to PyPI (B.L.I.T.Z installs `autobahn-client>=0.1.4`
  unpinned, so a release reaches new Pi flashes automatically; consider pinning
  `>=0.1.5` in the B.L.I.T.Z dependency list).
- Until the release lands, keep the venv patch step
  (`infra/pis/autobahn/patch_client.sh`) in the deploy path. If this PR merges
  verbatim (the `PWRDrive patch 2026-07-06` marker comments are part of the
  diff), the patch step no-ops on a 0.1.5 install via its marker guard; if the
  comments get reworded upstream, `git apply` in the step would fail — either
  way, retire the step explicitly once the fleet is on 0.1.5.
- No API changes; `_maintain_task` is a private attribute addition.
