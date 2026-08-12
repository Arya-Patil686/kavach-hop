# KAVACH — results

Every figure below is reproducible with the command shown beside it, and
`make verify` fails if any of them drifts from the artefacts that back it.

---

## What this is

**KAVACH** · A decision-support system for collision avoidance in the
small-satellite long tail.

Team bugs janta party · Hackers Occupied Pune, by Genesis · Vishwakarma Institute of Technology, Pune

> *Everyone else is trying to predict the risk more accurately. We are answering
> the question the operator is actually paid to answer, which is whether to burn
> fuel today or wait until tomorrow.*

---

## Problem statement

Small-satellite operators receive a high-volume, low-precision stream of
conjunction warnings but possess neither the astrodynamics expertise nor the
software to convert those warnings into fuel-efficient, risk-justified
manoeuvre decisions.

**The hook is the alert-to-manoeuvre ratio.** ISSAR 2025: more than 1.5 lakh
close-approach alerts concerning Indian satellites resolved into 14 LEO
manoeuvres, 4 GEO manoeuvres and 2 adjustments for Chandrayaan-2. The
operational burden is triage, not calculation.

---

## Prior work, and why the obvious approach fails

**The negative result comes first.** In 2019 ESA ran a public ML
competition on this exact dataset. 97 teams tried to beat a one-line baseline
that repeats the most recent risk value. **12 succeeded.**

We reproduced that baseline ourselves before building anything else:

```bash
make baseline
```

| Method | ESA score | MSE (high-risk) | F2 | Recall |
|---|---|---|---|---|
| **Latest-Risk-Prediction** | **24.71** `[5.20, 58.13]` | 12.16 | 0.492 | 0.753 |
| Persistence with drift | 28.81 | 11.99 | 0.416 | 0.774 |
| Constant floor | ∞ | 620 | 0.000 | 0.000 |

Trying *harder* than one line makes it worse. That is the strongest argument
against the obvious version of our own idea, and it is why this project is
framed as a decision problem rather than a prediction one.

---

## Solution and architecture

Six layers. **B, C and E carry the novelty**; A, D and F are established
methods implemented carefully, and we say so rather than dressing them up.

```
A  Ingestion & screening   SGP4 → filter cascade → Foster 2D Pc (+ Monte Carlo cross-check)
B  Risk forecaster         GRU + mixture density → distribution over final risk       [N1]
C  Decision engine         value of waiting · finite-horizon MDP · budget · abstention [N2-N4]
D  Manoeuvre solver        Clohessy-Wiltshire → grid-and-refine → re-propagation verify
E  Explanation & audit     rationale card · counterfactual · Merkle hash chain
F  Operator interface      3D orbital view · risk timeline · decision card · fleet triage
```

---

## The value-of-waiting engine (N2, our strongest claim)

An expected-value-of-sample-information calculation on one timeline.

```
C_now  = min_a  E_F [ cost(a) ]                    commit under what we know
C_wait = Σ_j p_j · min_a E_{F_j} [ cost(a) ]       see the next message, then commit
```

Both branches are evaluated against the **same** distribution over final risk —
waiting does not change what the risk will be, only whether we choose before or
after learning it. Because a minimum of expectations is concave, the value of
information is non-negative before costs; what makes waiting genuinely costly
is that the manoeuvre branch in `C_wait` is priced at the *later*, more
expensive epoch.

The output is an explicit act-or-wait recommendation plus the **decision
deadline** beyond which waiting is irrecoverable.

---

## Datasets, model design, evaluation protocol

D1 ESA Kelvins (162,634 CDMs / 13,154 events, 103 features) · D2 Celestrak GP
(16,108 objects fetched live) · D3 brute-force reference + SOCRATES · D4 Kessler
1.0.1 · D5 ISSAR 2025 (context only, **not** training).

**All five are wired in and validated, not merely cited.**

*D3 — screening validation.* Three independent checks run offline; a fourth
needs a network and did not.

1. **Brute-force reference** (`make screening`). The same catalogue is screened
   twice, once through the cascade and once with the geometric filters
   disabled. Over 3,000 objects and three days the cascade found **all 768
   close approaches the brute force found — filter recall 100%** — while
   discarding 48.2% of candidates. This is the binding check on the cascade.
   The screening epoch is pinned to the primary's own element-set epoch rather
   than "now", so the count reproduces for a given catalogue snapshot; against
   a freshly downloaded catalogue the absolute count will differ and the
   recall is the claim, not the count.

2. **Independent propagator** (`make propagation`). Everything in Layer A rests
   on SGP4, and unit tests written against our own implementation share its
   assumptions. So our propagation is compared against `dsgp4`, a separately
   written differentiable SGP4 in PyTorch: across 287 catalogue objects over 24
   hours the two agree to a **median worst-case 61 m and a maximum of 107 m**,
   100% inside a 500 m tolerance. That rules out a frame, epoch or unit error,
   which would appear here as kilometres.

3. **Layer A against ESA's own physics** (`make pc`). Every CDM carries both the
   encounter geometry and the collision probability ESA computed from it.
   Feeding their geometry to our Foster integral, using the published object
   spans for the hard-body radius, gives a **median residual of +0.155 decades**
   across 3,000 real CDMs, **correlation 0.83**, with the Monte Carlo
   cross-check agreeing on **97.9%** of rows. The one ambiguous scalar —
   whether a published span is a diameter or a radius — was fitted, and the fit
   independently recovered the physically correct convention
   (`HBR = 0.5 × (t_span + c_span)`, the sum of two radii).

4. **SOCRATES cross-reference — built, unit-tested, and NOT executed.**
   CelesTrak was unreachable from the development host
   for the whole session, so the live comparison never ran. What exists is the
   machinery: a parser that refuses to return an empty result on an
   unrecognised layout (a silent zero-record parse would let the validation
   "pass" having checked nothing), and a comparison stage that re-derives every
   external record with our own propagator and reports the disagreement. The
   comparison half is fully tested by round-tripping our own screening output
   through it; the parser half has never seen a live SOCRATES response and is
   marked unverified in its own docstring. Running `make screening` with
   network access completes it.

   It is also the *weakest* of the four by construction: SOCRATES consumes
   element sets published at a different epoch, so seconds of TCA disagreement
   would mean nothing either way. Checks 1–3 are the ones carrying the claim.

*D4 — Kessler synthetic CDMs* (`make synthetic`). Kessler 1.0.1 supplies the
CCSDS CDM object and the instrument covariances that floor our noise model.
Sequences are generated conditionally from real templates, inheriting the true
encounter geometry and varying only miss distance and covariance contraction,
with the risk label computed by our own Foster integral so it is consistent
with the physics being trained. Calibration against the real high-risk
population, p10/median/p90:

| | miss (m) | rel speed (m/s) | t_sigma_r (m) | c_sigma_t (m) |
|---|---|---|---|---|
| real | 336 / 2,582 / 17,682 | 3,813 / 13,167 / 14,768 | 1.7 / 5.4 / 9.2 | 1,435 / 8,923 / 85,666 |
| synthetic | 311 / 2,011 / 13,589 | 3,516 / 11,681 / 15,000 | 1.7 / 4.8 / 13.2 | 743 / 9,025 / 81,200 |

**Class augmentation did not help, and we say so.** Adding 400 synthetic
high-risk events to the training split — a sixfold increase in the tail, with
validation and test kept 100% real — moved the held-out ESA score from
**0.448 to 0.523**, i.e. *worse*. The likely reason is instructive: our
generator computes risk from geometry with the same integral the system
already uses, so it teaches the network a deterministic map it does not need,
while the real forecasting difficulty is the *sequence dynamics* of how ESA's
reported risk evolves as orbit determination improves. Synthetic data earns
its place in this project through the abstention stress test, not through
augmentation.

**Abstention stress test (N4) passes 5/5.** Constructed geometries absent from
the corpus — a 10 m/s loitering encounter, a covariance with a negative
eigenvalue, a condition number past 1e12, an unseen object class, GNSS-grade
state knowledge — were **all escalated, each for the reason it was built to
trip**, while a control drawn from real high-risk events was correctly
accepted. That is the claim "it knows when to stop talking", tested rather
than asserted.

**The honesty slide.** Of the labelled corpus we can actually score — 8,892
events with both a usable input history and a final CDM — **93 are high risk
(1.05%)**. ESA's official test split is truncated at two days and carries no
final-CDM risk, so it *cannot be scored offline*; every number here is from an
event-level split of the labelled training corpus, and we say so.

The metric is heavy-tailed: one event whose risk leaps from the `-30` floor to
`1e-6` inside the final two days contributes a squared error of ~590. A single
random split swings the score by two orders of magnitude, so we report pooled
scores with bootstrap confidence intervals.

---

## Results

```bash
make forecaster comparator replay
```

**Forecasting (O2), held-out split:**

| Model | ESA score | MSE | F2 | Recall |
|---|---|---|---|---|
| **KAVACH** (GRU + mixture density, baseline-anchored) | **0.448** | 0.210 | 0.468 | **0.929** |
| ESA Latest-Risk-Prediction baseline | 0.497 | 0.273 | 0.551 | 0.857 |
| LightGBM comparator (same anchoring, same rule) | 3.042 | 0.895 | 0.294 | 0.286 |

We beat the baseline, and the tree comparator — trained with identical
anchoring and the identical submission rule so the comparison measures
architectures rather than decision rules — does not.

**Calibration (O2)** — `make calibration`, plot at
`artifacts/reliability_diagram.png`:

| Measure | val | test |
|---|---|---|
| PIT-based ECE | 0.132 | 0.131 |
| **ECE on P(final risk ≥ 1e-6)** | **0.007** | **0.011** |

The second row is the one to read, and here is why. The PIT check assumes a
continuous target and ours is not: four events in five land exactly on the
`-30` floor, which is an atom, and a continuous density evaluated at an atom
returns a CDF near 0.5 however good the forecast is. The PIT histogram in
panel 2 of the figure shows that spike directly. The ~0.13 is therefore mostly
measuring "point mass versus narrow continuous bump", not forecast quality.

`P(final risk ≥ 1e-6)` has no atom problem, is a plain binary probability, and
is the exact quantity the decision engine consumes — and there the forecaster
is calibrated to about one percentage point.

**Historical replay (O5), 8,892 events, 93 high-risk:**

Section 9 makes missed high-risk events a hard constraint — *"Zero. This is a
hard constraint, not a metric to trade against."* The shipped configuration
honours it.

| | Fixed threshold | KAVACH (τ = 0.04) |
|---|---|---|
| **Missed high-risk events** | 18 | **0** |
| Manoeuvres recommended | 1,430 | **1,342** (−6.2%) |
| Total delta-v | 1.116 m/s | **0.962 m/s** (−13.8%) |
| Escalated to a human | 0 | 1,978 (22.2%) |

Held-out test split, same setting: **0 missed against 2**, 216 burns against
221, 0.152 m/s against 0.179 (−15.4%), escalation 22.0%.

**The constraint is met, and it is not free.** Its price is analyst time, not
propellant. The full frontier (`artifacts/zero_miss_sweep.json`):

| τ | Missed | Burns saved | Delta-v saved | Escalation rate |
|---|---|---|---|---|
| **0.04** | **0** | 6.2% | 13.8% | **22.2%** |
| 0.05 | 1 | 13.1% | 18.1% | 18.4% |
| 0.075 | 1 | 24.9% | 24.1% | 11.3% |
| 0.10 | 3 | 33.2% | 26.1% | 7.0% |

Every row still beats the fixed rule on burns, propellant *and* safety
simultaneously. Going from zero missed to three buys back a fivefold cut in
analyst load and most of the manoeuvre saving. We ship the zero because the
specification calls it a constraint, and we expose τ as a named constant so an
operator can make the opposite trade knowingly.

τ was selected on the validation split and the frontier confirmed on held-out
test, the same discipline applied to the ESA submission rule.

### The result this replaces, and why

An earlier configuration spent *more* delta-v than the threshold rule. Two
findings turned that around, and both are worth a sentence in the room because
they are the substance of the contribution:

**Waiting is priced in propellant, and that is what the earlier configuration
could not pay for.** The threshold rule fires on the first crossing, a median
6.3 days out. Delta-v for a fixed displacement scales as 1/lead-time, so a
policy that defers to the last message commits around 2.0 days out and pays
roughly twice as much for each burn it does make — which at the time meant it
had to avoid over half of them just to break even, and it was avoiding 4%.

The shipped configuration does not have that problem, and it is worth being
precise about why rather than implying the trade-off was argued away. Under the
chance constraint the policy commits *earlier*, not later: a median burn lead
of **6.40 days against the threshold rule's 6.30**, and a mean per-burn cost of
0.00072 m/s against 0.00078 — a cost ratio of **0.92**. It is no longer paying
a lateness penalty at all, so the propellant saving comes from burning less
often rather than from burning more cheaply.

**Two ceilings decide whether that is achievable** (`scripts/information_ceiling.py`).
80.1% of wasted burns had *already visibly decayed* by the last admissible
message, so the best conceivable waiting policy avoids 75.9% of burns — the
headroom exists. On the safety side, only 18 of 93 dangerous events never cross
the threshold in admissible data at all, and just 5 more spike and dip before
the last message; a perfect waiting policy misses 23.

Measuring against those ceilings is what located the real defect. It was not
cost calibration: it was summarising a strongly bimodal forecast by its mean and
standard deviation, which manufactures a probability tail the mixture never
contained and, because expected probability weights by 10^risk, swamps the
decision. Carrying the mixture through, and reading the operator's threshold as
a chance constraint on the outcome rather than on its expectation, produced the
table above.

## Impact, quantified

- **Mission life.** Avoided manoeuvres convert to retained propellant; the
  conversion factor (station-keeping m/s per year) is reported alongside any
  months figure rather than hidden inside it.
- **Debris prevented.** One fragmentation event adds thousands of tracked
  objects. 4,651 objects were added to the population in 2025, a record.
- **Analyst capacity.** Expected-cost triage compresses the alert stream into a
  short ordered list.
- **Sovereign capability.** Runs entirely on public data, self-hostable,
  offline-capable — aligned with IS4OM, Project NETRA and the Debris-Free Space
  Mission 2030 commitment.

Addressable now: ~60 Indian space startups registered with ISRO, 140+ Indian
satellites in orbit.

---

## Roadmap, deployment, compliance

**Deployment tiers.** Hosted free tier for university programmes · self-hosted
full Docker stack with no data leaving the operator's jurisdiction ·
institutional with higher cadence and fleet dashboards.

**Repository.** 166 tests, CI on every push, `make all` reproduces
every number above and `make verify` fails if any of them drifts — including
the guidance the interface itself shows, which is measured from the live engine
into `artifacts/demo_narrative.json` rather than written by hand, so a retrain
that moves a recommendation breaks the build instead of quietly leaving a judge
pointed at a control that no longer does what the text beside it promises.

**The gate earns its place — a worked example.** Late in development, adding
the augmentation experiment to the pipeline introduced a bug: the training
script's `--out` flag redirects the metrics JSON, but the model weights follow
`--model-dir`, which defaulted to the shipped path. The augmentation run — the
one that trains a model we *publish as worse* — therefore overwrote the
production ensemble. Every downstream stage, the replay, the τ frontier and the
live API included, would have served the degraded model, and every number would
have remained perfectly consistent with every other number. Nothing that
compares documents to artefacts could see it, because the artefacts were all
faithfully describing the wrong model.

`make verify` caught it within minutes, and caught it on the interface's
demonstration guidance: a control that had recommended a burn at 30 m/s
started escalating instead. The check noticed because it *re-runs the live
engine* rather than diffing text. The lesson generalises past this project —
a machine-learning pipeline that only checks internal consistency cannot detect
serving the wrong model, and internal consistency is exactly what a silent
model swap preserves. The script now refuses `--augment` against the default
model directory, so the class of bug is closed rather than the instance.

**AI tool declaration.** Generative AI assistance was used for literature
survey, drafting and boilerplate. Model design, astrodynamics implementation,
evaluation and analysis are the team's own work.

---

## Questions this invites

**"ESA reported baseline scores near 0.6 — why is yours 24.7?"**
Different evaluation set. ESA scored on a private test split we cannot access;
we score on an event-level split of the labelled corpus and pool all 93
high-risk events. What is reproduced is ESA's *method and metric*, not their
absolute number, and the KAVACH-versus-baseline comparison is run under
identical conditions.

**"Your model only beats the baseline by 0.08."**
Correct, and the bootstrap intervals overlap. The contribution is the decision
layer, not the regressor — which is why the replay, not the ESA score, is the
result we lead with.

**"Why did the delta-v go the wrong way?"**
Because waiting is genuinely priced in propellant, and we would rather show
that than quietly switch to a metric that flatters us. See Slide 7.

**"Is the physics right?"**
The Foster 2D integral is checked against a closed form (isotropic zero-miss
reduces to a Rayleigh CDF) and against an independent Monte Carlo sampler
across five geometries. Screening against the live catalogue caught two real
defects, both now regression-tested.
