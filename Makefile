# KAVACH — reproducible pipeline.
#
#   make setup      install the Python environment
#   make data       fetch the ESA corpus and the live catalogue
#   make all        reproduce every number in the submission, in order
#   make serve      run the API and the interface

PY := .venv/bin/python
PIP := .venv/bin/pip

.PHONY: help setup data baseline forecaster comparator calibration propagation pc synthetic augmented ceiling sweep frontier screening replay narrative all verify test lint serve api ui demo reset-demo docker clean

help:
	@grep -E '^[a-z-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

setup: ## Create the virtualenv and install the backend
	python3 -m venv .venv
	$(PIP) install -q --upgrade pip setuptools wheel
	$(PIP) install -e "backend[dev]"

data: ## Fetch the Kelvins corpus (D1) and the Celestrak catalogue (D2)
	./scripts/fetch_kelvins.sh
	$(PY) scripts/fetch_catalogue.py --group active

baseline: ## O1 — reproduce the ESA Latest-Risk-Prediction baseline
	$(PY) scripts/train_baseline.py

forecaster: ## O2 — train the distributional risk forecaster
	$(PY) scripts/train_forecaster.py --members 5 --epochs 40

comparator: ## Train the interpretable LightGBM/SHAP comparator
	$(PY) scripts/train_comparator.py

screening: ## D3 — validate the screening cascade against a brute-force reference
	$(PY) scripts/validate_screening.py --norad-id 25544

pc: ## Validate the collision probability against ESA's own published values
	$(PY) scripts/validate_pc.py --monte-carlo-samples 20000

propagation: ## Cross-check SGP4 against dsgp4, an independent implementation
	$(PY) scripts/validate_propagation.py

synthetic: ## D4 — Kessler synthetic CDMs + abstention stress test
	$(PY) scripts/generate_synthetic.py

# The negative result. It is quoted in the submission, so it is reproduced by
# the same command as everything else rather than remembered from a run nobody
# can repeat -- which is how its baseline half went stale once already.
#
# --model-dir is not optional here. Without it this writes over the shipped
# ensemble with the deliberately-worse one, and every downstream target --
# replay, frontier, the demonstration guidance, the running API -- silently
# starts serving the model we are publishing as the bad result.
augmented: synthetic ## D4 — retrain on augmented data (this makes the model worse)
	$(PY) scripts/train_forecaster.py --members 5 --epochs 40 \
		--augment data/processed/synthetic_high_risk.csv \
		--model-dir data/models/augmented \
		--out artifacts/forecaster_augmented.json

calibration: ## O2 — expected calibration error and the reliability diagram
	$(PY) scripts/plot_calibration.py

ceiling: ## Bound how many wasted burns any waiting policy could avoid
	$(PY) scripts/information_ceiling.py

sweep: ## Search operating points on threshold x cost x chance-constraint
	$(PY) scripts/sweep_operating_point.py

frontier: ## The tau frontier and the held-out replay quoted in the submission
	$(PY) scripts/sweep_operating_point.py --split all \
		--thresholds -6.0 --disruption-multipliers 1.0 \
		--chance-taus 0.005 0.01 0.02 0.03 0.04 0.05 0.075 0.10 \
		--out artifacts/zero_miss_sweep.json
	$(PY) scripts/run_replay.py --split test --chance-tau 0.04 \
		--out artifacts/replay_test_tau004.json

replay: ## O5 — historical replay, the headline number (+ the per-event trace)
	$(PY) scripts/run_replay.py --split all --chance-tau 0.04 \
		--trace artifacts/replay_trace.json

narrative: ## Re-measure the guidance the interface shows (must follow frontier)
	$(PY) scripts/derive_demo_narrative.py

# Order matters: nothing is meaningful until the baseline number exists, and
# the demonstration guidance is measured last because it reads the frontier.
all: baseline forecaster comparator calibration propagation pc screening synthetic ceiling replay frontier narrative augmented ## Reproduce every result

verify: ## Check every figure in docs/RESULTS.md against the artefacts
	$(PY) scripts/verify_submission.py

test: ## Run the test suite
	$(PY) -m pytest backend/tests -q

lint: ## Lint the backend
	.venv/bin/ruff check backend scripts

api: ## Run the API on :8000
	.venv/bin/uvicorn kavach.api.main:app --app-dir backend --reload --port 8000

ui: ## Run the interface on :5173
	cd frontend && npm install && npm run dev

# The demonstration path. Deliberately NOT `make ui`, which runs the Vite dev
# server: React StrictMode double-invokes every effect there, so each landing
# fetch fires twice -- including the 2 MB replay trace. That is invisible while
# developing and embarrassing in front of judges. This builds the production
# bundle and serves it, where effects fire once.
demo: ## Build and serve the interface + API together, for a live demonstration
	@echo "Building the production bundle ..."
	@cd frontend && npm run build >/dev/null
	@echo "Starting the API (models take ~10s to load) ..."
	@trap 'kill 0' EXIT INT TERM; \
	 .venv/bin/uvicorn kavach.api.main:app --app-dir backend --port 8000 \
	    >/tmp/kavach-api.log 2>&1 & \
	 until curl -sf http://localhost:8000/api/health 2>/dev/null \
	    | grep -q '"status":"ok"'; do sleep 0.5; done; \
	 echo ""; \
	 echo "  KAVACH is up:  http://localhost:4173"; \
	 echo "  API log:       /tmp/kavach-api.log"; \
	 echo "  Ctrl-C stops both."; \
	 echo ""; \
	 npm --prefix frontend run preview & \
	 wait

serve: ## Reminder for running both halves
	@echo "For a demonstration use 'make demo' (production build, one command)."
	@echo "For development run 'make api' and 'make ui', or 'docker compose up --build'."

docker: ## Build and run the whole stack
	docker compose up --build

# The log is append-only by design, so a second run in one sitting opens with
# the first run's records still in the audit panel and "falsify record #0"
# pointing at a stale one. Clearing it is a demonstration concern, not a build
# one, which is why it is its own target: `make clean` would also throw away
# artefacts that take an hour to rebuild.
reset-demo: ## Clear the decision log between demonstration sittings
	@rm -f artifacts/decisions.jsonl
	@echo "Decision log cleared. Restart the API so it reloads an empty chain."

# data/models is emptied wholesale, not by a *.pt glob: that glob does not match
# data/models/augmented/, so the deliberately-degraded ensemble survived
# `make clean` and a "clean-room" rebuild was not one.
#
# decisions.jsonl is named separately for the same class of reason: it is
# .jsonl, so `artifacts/*.json` never matched it and the audit log outlived
# every "clean" rebuild.
clean: ## Remove generated artefacts (keeps the downloaded corpus)
	rm -rf artifacts/*.json artifacts/*.log data/models
	rm -f artifacts/decisions.jsonl
	rm -f frontend/src/generated/demoNarrative.json
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
