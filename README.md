# KAVACH

**A decision-support system for collision avoidance in the small-satellite long tail.**

> Everyone else is trying to predict the risk more accurately. We are answering
> the question the operator is actually paid to answer, which is whether to burn
> fuel today or wait until tomorrow.

Team **HyperNova** · IIC 3.0, Manipal University Jaipur · Aerotech & Aerospace Innovation

---

## The problem, and the trap

A Conjunction Data Message tells a satellite operator that something might hit
them. It does not tell them what to do about it. For large agencies that gap is
filled by a dedicated flight dynamics team. For the ~2,000 small satellites
launched each year by universities, startups and emerging national programmes,
it is filled by nothing at all.

The intuitive project here is "an AI model that predicts satellite collisions
better." **That experiment has already been run at scale and the result was
published.** In 2019 ESA released 15,321 real conjunction events and challenged
97 teams to forecast final collision risk better than a one-line baseline that
simply repeats the most recent risk value. Twelve succeeded.

So the first thing this repository does is reproduce that baseline:

```bash
python scripts/train_baseline.py
```

| Method | ESA score | MSE (high-risk) | F2 | Recall |
|---|---|---|---|---|
| **Latest-Risk-Prediction** (ESA baseline) | **24.71** `[5.20, 58.13]` | 12.16 | 0.492 | 0.753 |
| Persistence with drift | 28.81 | 11.99 | 0.416 | 0.774 |
| Constant floor | ∞ | 620 | 0.000 | 0.000 |

Trying *harder* than one line makes it worse. That is ESA's finding, reproduced
independently, before anything else was built. Every number KAVACH reports is
stated against this one.

KAVACH therefore reframes the problem from **prediction** to **decision under
uncertainty and budget constraint**.

---

## What it does

The operator registers a spacecraft by catalogue number and four mission
parameters — hard-body radius, delta-v budget, propulsion type, acceptable risk
threshold. KAVACH then screens the public catalogue, and for every conjunction
it returns:

- **an act-now-or-wait recommendation**, with the decision deadline beyond
  which waiting is irrecoverable;
- **an executable burn** when one is warranted — delta-v, direction, epoch,
  verified by re-propagation;
- **a plain-language rationale** and a counterfactual stating what happens if
  the operator does nothing;
- **a sealed audit record** in a tamper-evident hash chain.

---

## Architecture

Six layers. B, C and E carry the novelty; A, D and F are established methods
implemented carefully, and we say so rather than dressing them up.

| Layer | What it does | Module |
|---|---|---|
| **A** Ingestion & screening | SGP4/SDP4 propagation, apogee–perigee → orbit-path → time filter cascade, Foster 2D probability of collision with Alfriend–Akella formulation, Monte Carlo cross-check | [`astro/`](backend/kavach/astro) |
| **B** Risk forecaster | GRU encoder + mixture-density head over the CDM history; deep ensemble + MC dropout; LightGBM/SHAP comparator | [`ml/`](backend/kavach/ml) |
| **C** Decision engine | Value-of-waiting, finite-horizon MDP by backward induction, lifetime budget coupling, abstention gate | [`decision/`](backend/kavach/decision) |
| **D** Manoeuvre solver | Clohessy–Wiltshire relative dynamics, grid-and-refine search, re-propagation verification | [`solver/`](backend/kavach/solver) |
| **E** Explanation & audit | Rationale cards, counterfactuals, Merkle hash chain | [`audit/`](backend/kavach/audit) |
| **F** Operator interface | three.js orbital view, risk timeline with forecast band, decision card, fleet triage | [`frontend/`](frontend) |

### The four novelty claims

- **N1 — Distributional risk forecasting against the honest baseline.** We
  predict a full distribution over final log-risk, which is what a decision
  engine downstream actually needs, and we report the comparison against ESA's
  baseline whether or not it flatters us.
- **N2 — The value-of-waiting engine (our strongest claim).** An expected-value-of-sample-information
  calculation: the expected cost of deciding now against the expected cost of
  deciding after the next message, plus the decision deadline. To our knowledge
  no open system exposes this to operators. Over historical replay of 8,892 real
  ESA events it beats a fixed-threshold policy on all three axes at once —
  **zero missed high-risk events against 18, 6.2% fewer manoeuvres, 13.8% less
  delta-v**, at an escalation rate of 22%. Zero missed events is a hard
  constraint in the specification, so that is the shipped operating point;
  loosening it to three missed buys back a 33% manoeuvre saving and a 7%
  escalation rate.
- **N3 — Manoeuvre decisions coupled to the lifetime propellant budget.**
  Delta-v is priced as a depleting mission resource via a shadow price, not as a
  per-event expense.
- **N4 — Calibrated abstention as a first-class output.** Of 15,321 events only
  30 carry a final risk at or above 1e-4. The system detects when an event lies
  outside its training distribution and escalates rather than guessing.

---

## Running it

### What this repository does and does not contain

It contains source, tests, configuration and the results document. It contains
**no datasets, no trained weights and no generated artefacts** — those are
several hundred megabytes, they are all reproducible from a fixed seed, and a
committed catalogue snapshot would defeat the point of screening against a live
one.

So a fresh clone needs three commands before the system will run, and they are
not instant:

| Step | Command | Time | What it fetches or makes |
|---|---|---|---|
| 1 | `make setup` | ~2 min | Virtualenv and dependencies (PyTorch is the bulk) |
| 2 | `make data` | ~5–20 min | ESA Kelvins corpus (~230 MB) and the live Celestrak catalogue |
| 3 | `make all` | ~25 min | Every artefact and both model ensembles |
| 4 | `make verify` | ~1 min | Checks all 78 claims against what step 3 produced |

Step 2 is the unpredictable one: ESA's host is slow and drops connections at
random offsets, so `fetch_kelvins.sh` retries with backoff and accepts a
download only when its byte count matches `Content-Length`. Step 3 is dominated
by training the forecaster ensemble twice — once for the shipped model and once
for the augmentation experiment that is published as a negative result.

**Before step 3 finishes**, `pytest` passes in full (the tests build their own
fixtures and need neither corpus nor weights), but the API reports
`degraded` on `/health` and names what is missing, and the interface renders
with its panels showing their unavailable state rather than breaking.

### Prerequisites

Python 3.10+, Node 20+. Docker optional.

### Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -e "backend[dev]"
```

### Get the data

```bash
./scripts/fetch_kelvins.sh
```

Downloads the ESA Kelvins corpus (dataset D1) directly from ESA — no Kaggle
account needed. The host is slow and drops connections at random offsets, so
the script retries with backoff and only accepts a download whose byte count
matches `Content-Length`.

```bash
.venv/bin/python scripts/fetch_catalogue.py --group active
```

Fetches the current Celestrak GP catalogue (dataset D2) — this is what makes the
demonstration live rather than a replay of 2019.

### Reproduce every result

```bash
.venv/bin/python scripts/train_baseline.py     # O1 — the honest benchmark
.venv/bin/python scripts/train_forecaster.py   # O2 — the distributional forecaster
.venv/bin/python scripts/train_comparator.py   # the interpretable comparator
.venv/bin/python scripts/plot_calibration.py   # O2 — ECE + reliability diagram
.venv/bin/python scripts/validate_pc.py        # Layer A against ESA's own Pc values
.venv/bin/python scripts/validate_screening.py # D3 — cascade against brute force
.venv/bin/python scripts/generate_synthetic.py # D4 — Kessler synthetic CDMs
.venv/bin/python scripts/run_replay.py         # O5 — the headline number
.venv/bin/python scripts/derive_demo_narrative.py  # what the interface tells you to try
```

Or `make all`, which runs them in dependency order.

Then `make verify`, which checks every figure quoted in `docs/RESULTS.md`
against the artefacts and re-runs the engine at the four points the interface's
"what to try" panel names. The panel's numbers are generated from
`artifacts/demo_narrative.json`, not typed, so a retrain that moves the flip
fails the gate rather than leaving the on-screen instructions pointing at a
control that no longer does what they promise.

### Run the system

```bash
make demo
```

Builds the production bundle, starts the API, waits for the models to load and
serves both on <http://localhost:4173>. Ctrl-C stops both. Use this for
demonstrations rather than the dev server: React StrictMode double-invokes every
effect in development, so each panel fetches twice.

For development, in two terminals:

```bash
make api
make ui
```

Interface on <http://localhost:5173>, API docs on <http://localhost:8000/docs>.

`make reset-demo` clears the decision log between sittings; it is append-only,
so a second run otherwise opens with the first run's records still in the audit
panel.

### Or with Docker

```bash
docker compose up --build
```

### Tests

```bash
.venv/bin/python -m pytest backend/tests -q
```

---

## Datasets

All public. This is deliberate: it makes the feasibility argument unassailable
and means nothing in the demonstration depends on access we do not have.

| | Dataset | Role |
|---|---|---|
| **D1** | ESA Kelvins Collision Avoidance Challenge (162,634 CDMs / 13,154 events train; 24,484 / 2,167 test; 103 features) | Trains and validates the forecaster; supplies the historical replay corpus |
| **D2** | Celestrak / Space-Track GP catalogue | Live screening, SGP4 propagation, the 3D demonstration |
| **D3** | Brute-force reference · `dsgp4` independent propagator · ESA's own Pc values · Celestrak SOCRATES | Cross-validation of Layer A (`make screening`, `make propagation`, `make pc`). The SOCRATES leg is built and unit-tested but has not run — CelesTrak was unreachable; the other three did and passed. |
| **D4** | Kessler 1.0.1 synthetic CDM generation | High-risk class augmentation and abstention stress-testing (`make synthetic`) |
| **D5** | ISRO ISSAR 2025 | Impact quantification and Indian operational context **only** — not used for training |

### The honesty slide

Thirty events in the entire corpus carry a final risk at or above one in ten
thousand. In the labelled subset we can actually score (8,892 events with both a
usable input history and a final CDM), **93 are high risk — 1.05%**. We state
this imbalance explicitly rather than let a judge discover it in questioning. It
is also the direct motivation for both the cost-sensitive loss and the
abstention gate.

**ESA's official test split cannot be scored offline.** `test_data.csv` is
truncated at two days to closest approach and carries no final-CDM risk; ESA
withheld those labels to run the competition and never released them. Every
number here is therefore produced on an event-level split of the labelled
training corpus, and we say so rather than quietly scoring on a file that cannot
be scored.

---

## Deviations from the project document

Stated explicitly rather than silently absorbed:

- **`poliastro` is not used.** It was archived by its maintainers in 2023 and
  does not install on Python 3.12. Its role here — two-body mechanics and
  relative dynamics — is served by `astropy` plus the custom Clohessy–Wiltshire
  and Gauss variational implementations in [`astro/relative.py`](backend/kavach/astro/relative.py),
  which is code we needed to own and test anyway.
- **The evaluation protocol is pooled with a bootstrap interval**, not a single
  held-out split. ESA's metric is extremely heavy-tailed on this corpus: one
  event whose risk leaps from the `-30` floor to `1e-6` inside the final two
  days contributes a squared error of ~590, and whether it lands in your fold
  moves the score by two orders of magnitude. A single split would be quoting
  noise.

---

## AI tool declaration

Generative AI assistance was used for literature survey, drafting and
boilerplate. Model design, astrodynamics implementation, evaluation and analysis
are the team's own work.

---

## References

[1] Uriot et al., "Spacecraft Collision Avoidance Challenge: design and results
of a machine learning competition," *Astrodynamics*, 2021. arXiv:2008.03069 ·
[2] ESA Kelvins competition platform ·
[6] "Kessler: a machine learning library for spacecraft collision avoidance,"
8th European Conference on Space Debris, 2021 ·
[7] "A Markov Decision Process Framework for Early Maneuver Decisions in
Satellite Collision Avoidance," arXiv:2508.05876, 2025 ·
[8] Foster & Estes, NASA JSC, 1992 ·
[9] Akella & Alfriend, *JGCD*, 2000 ·
[11] CCSDS 508.0-B-1, Conjunction Data Message ·
[12] Vallado et al., "Revisiting Spacetrack Report Number 3," 2006 ·
[13] ISRO, *Indian Space Situational Assessment Report 2025*.

Full list in the project document, Section 14.

---

## Licence

Not yet licensed. All rights reserved by the authors pending a decision; if you
want to use any of this, ask.
