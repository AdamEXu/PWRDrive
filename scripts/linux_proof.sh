#!/usr/bin/env bash
# Linux headless-core proof (DoD: "headless core proven on a plain Linux host", DESIGN §3.0).
#
# Runs the headless core inside a plain linux/arm64 python:3.12-slim container — NO GL
# libraries installed — installs the project with uv, then runs, under MUJOCO_GL=disable:
#   * scripts/linux_proof.py  (reset -> step(500) -> state -> record + purity + determinism)
#   * the purity + determinism pytest contracts
#
# The repo is mounted read-only; uv writes its venv to a tmpfs inside the container so the
# host tree is never mutated. Invoked by `make linux-proof`.
#
# Requires a working Docker daemon (colima/podman/Docker Desktop). If none is available,
# `make linux-proof` says so and points at the CI workflow instead — we never fake it.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${PWRDRIVE_LINUX_IMAGE:-python:3.12-slim}"
PLATFORM="${PWRDRIVE_LINUX_PLATFORM:-linux/arm64}"

if ! docker info >/dev/null 2>&1; then
  echo "error: no Docker daemon reachable. Start Docker Desktop / colima / podman, or" >&2
  echo "       rely on the ubuntu headless-core job in .github/workflows/ci.yml." >&2
  exit 2
fi

echo "== PWRDrive Linux headless proof =="
echo "image:    ${IMAGE} (${PLATFORM})"
DIGEST="$(docker image inspect "${IMAGE}" --format '{{index .RepoDigests 0}}' 2>/dev/null || true)"
echo "digest:   ${DIGEST:-<not pulled yet>}"
echo "repo:     ${REPO}"
echo

# The in-container script. uv is fetched from its official installer (the slim image has
# no uv); the project is synced into a container-local venv (--project points at the RO
# mount but UV_PROJECT_ENVIRONMENT lives on tmpfs). We deliberately install NOTHING that
# pulls in a GL stack — python:3.12-slim ships no libGL/EGL/OSMesa.
docker run --rm \
  --platform "${PLATFORM}" \
  -e MUJOCO_GL=disable \
  -e UV_PROJECT_ENVIRONMENT=/venv \
  -e UV_LINK_MODE=copy \
  -e UV_NO_CACHE=1 \
  -v "${REPO}:/src:ro" \
  "${IMAGE}" \
  bash -euo pipefail -c '
    echo "--- container: $(python --version), $(uname -m), $(cat /etc/os-release | grep PRETTY_NAME)"
    echo "--- confirming NO GL libraries present in the image ---"
    if ldconfig -p 2>/dev/null | grep -Ei "libGL|libEGL|libOSMesa|libGLX" ; then
      echo "FAIL: a GL library is present in the image — not a clean headless host" >&2
      exit 1
    fi
    echo "  (none found: libGL/libEGL/libOSMesa/libGLX absent)"

    echo "--- installing uv ---"
    export PATH="/root/.local/bin:$PATH"
    pip install --quiet --root-user-action=ignore uv

    echo "--- uv sync (headless deps into /venv; no GL packages) ---"
    # Copy the read-only source into a writable tree so uv can build the local wheel.
    cp -a /src /work
    cd /work
    uv sync --frozen --no-dev --python 3.12

    echo "--- MUJOCO_GL=$MUJOCO_GL : proof driver ---"
    uv run --no-dev python scripts/linux_proof.py

    echo "--- MUJOCO_GL=$MUJOCO_GL : purity + determinism pytest contracts ---"
    uv run --with pytest python -m pytest tests/test_purity.py tests/test_determinism.py -q

    echo "ALL_LINUX_CHECKS_OK"
  '
