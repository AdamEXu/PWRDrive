# PWRDrive — dev tasks. uv only (see CLAUDE.md); never pip / bare python.
#
#   make test          full test suite
#   make headless-test purity + determinism with MUJOCO_GL=disable (the §3.0 core gate)
#   make perf          worst-case realtime-factor gate (504 fuel + 6 robots)
#   make linux-proof   run the headless core in a clean Linux container (DoD proof)
#   make run           launch the sandbox (top-down window, keyboard)
#   make battleroom    launch the 6-robot 3v3 battleroom config
#   make assets        build the CAD mesh cache (GLB -> OBJ) for the mesh/feed visuals
#   make field         regenerate assets/field/rebuilt_2026.toml from the field CAD
#   make lint          ruff check
#   make format        ruff format + autofix

.DEFAULT_GOAL := help
.PHONY: help test headless-test perf linux-proof run battleroom assets field lint format sync

help: ## show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

sync: ## sync the uv environment
	uv sync

test: ## full test suite
	uv run pytest -q

headless-test: ## §3.0 core gate: purity + determinism, GL disabled
	MUJOCO_GL=disable uv run pytest tests/test_purity.py tests/test_determinism.py -q

perf: ## worst-case realtime-factor gate (504 fuel + 6 robots, >= 1.5x)
	uv run python scripts/perf_check.py

linux-proof: ## run the headless core in a clean Linux container (DoD; needs Docker)
	bash scripts/linux_proof.sh

run: ## launch the sandbox (top-down window, keyboard)
	uv run pwrdrive run

battleroom: ## launch the 6-robot 3v3 battleroom config
	uv run pwrdrive run --config configs/battleroom.toml

assets: ## build the CAD mesh cache (GLB -> OBJ) for mesh/feed visuals
	uv run python -m pwrdrive.assets.pipeline

field: ## regenerate assets/field/rebuilt_2026.toml from the field CAD (single source of truth)
	uv run python -m scripts.gen_field_from_cad

lint: ## ruff check
	uv run ruff check .

format: ## ruff format + autofix
	uv run ruff format .
	uv run ruff check --fix .

# --- emulated-Pi backend (Wave B: autobahn + real backend + shim + config) ----
.PHONY: pis-autobahn pis-backend pis-config pis-shim pis-deploy pis-status

pis-autobahn: ## build+deploy the autobahn node (binary + systemd unit) to all VMs
	bash infra/pis/autobahn/deploy.sh

pis-backend: ## rsync real backend + build py3.12 venvs in all VMs
	bash infra/pis/backend/deploy.sh

pis-config: ## regenerate the sim Thrift config blob + push config files to all VMs
	bash infra/pis/config/push.sh

pis-shim: ## install the pi-shim systemd units (pos-extrapolator / april-server)
	bash infra/pis/shim/deploy.sh

pis-deploy: pis-autobahn pis-backend pis-config pis-shim ## full Wave-B deploy to all VMs

pis-status: ## show autobahn + backend service state across all VMs
	@for vm in pi-main pi-cam1 pi-cam2; do echo "--- $$vm ---"; \
	  multipass exec $$vm -- bash -c 'for s in autobahn pos-extrapolator april-server; do \
	    systemctl is-enabled $$s.service >/dev/null 2>&1 && printf "%-18s %s (restarts=%s)\n" $$s "$$(systemctl is-active $$s.service)" "$$(systemctl show $$s.service -p NRestarts --value)"; done'; done
