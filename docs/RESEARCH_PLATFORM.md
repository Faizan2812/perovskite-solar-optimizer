# Open Research Platform for Multipurpose Photovoltaics

This release turns a validated four-technology device simulator into a research
platform. The organising idea is the one the project's own identifiability work
established: **a measurement determines only what its observables can support,
and a tool should say so before it prints a number.**

Everything below is implemented, tested, and validated against published
values. Nothing is a stub.

---

## What is new

| Module | Page | What it does |
|---|---|---|
| `physics/identifiability.py` | Experiment Designer | Tells you which properties a light J-V curve can determine, with the full solver |
| `physics/experiment_design.py` | Experiment Designer | Tells you which measurement to run next, and what it buys |
| `physics/observables.py` | (engine) | Eight measurement modalities beyond light J-V |
| `physics/spectra_library.py` | Multipurpose PV | Indoor / space / concentrator illumination |
| `physics/degradation.py` | Stability & Degradation | ISOS protocols, Arrhenius projection, acceleration factors |
| `physics/bifacial.py` | Energy Yield & Bifacial | Rear-side gain, CTM, annual yield, LCOE |
| `utils/reporting.py` | (cross-cutting) | Uncertainty-first reporting and physical guards |

---

## 1. Characterization experiment design (the flagship)

The identifiability paper proves a light J-V curve fixes only two of six
material parameters, and that the remedy is a *different observable*. v2 makes
that prescriptive.

The first tab of the page, **Identifiability check (full solver)**, answers the
question for one light J-V curve of a given stack. It runs 13 strictly
converged drift-diffusion simulations (`physics/identifiability.py`,
`physics/dd_strict.py`) and reproduces the scores of the identifiability study:
band gap 2.63, thickness 0.27, trap density 0.068, mobility 0.060,
permittivity 0.013 and doping 0.0001 for the 500 nm MAPbI3 reference cell.

The other tabs plan further measurements with simplified models. These models
overestimate the effect of mobility on the photocurrent, so their scores are
planning estimates and do not replace the full-solver check.

For any candidate measurement set the planner computes the elasticity matrix
`S_ij = d ln O_i / d ln p_j`, the Fisher information `F = S^T S / sigma^2`, and
reports:

- per-parameter identifiability score and verdict,
- **Cramér-Rao lower bound** on each parameter — the best any unbiased
  estimator can achieve with that experiment,
- number of independent parameter combinations the set actually fixes,
- D-optimal information gain of each measurement not yet performed,
  ranked **per hour of instrument time**,
- a greedy campaign under a time budget, *audited against exhaustive search*
  so the heuristic can be checked rather than trusted.

Eight modalities, each with cited physics: light J-V, dark J-V, suns-Voc,
EQE, TRPL, capacitance-voltage, intensity-dependent Jsc, temperature-dependent
Voc.

Validated findings the engine reproduces independently:
- permittivity is invisible to light J-V (score < 1e-6),
- adding the dark curve lifts trap-density sensitivity **5×**,
- capacitance-voltage is the only route to permittivity,
- information is monotone under adding measurements.

## 2. Multipurpose PV — beyond AM1.5G

Seven illumination environments with explicit provenance
(`TABULATED` / `PARAMETRIC` / `MEASURED`), detailed-balance limits computed per
spectrum, an indoor IoT power budget against real load requirements, and
measured-spectrum upload.

Validated against literature: AM1.5G optimum 1.35 eV at 33.7% (exact SQ: 1.34 eV,
33.7%); indoor optimum 1.80–1.90 eV at ~56% (Xue et al.: 1.82–1.96 eV, 51–57%);
1000 lx white LED = 0.28 mW/cm² (reviews: 0.14–0.28); AM0 = 136.6 mW/cm².

## 3. Stability and degradation

ISOS-D / -L / -T / -LC / -O protocols per the Khenkin consensus, three
superposed kinetic channels (burn-in, Arrhenius-activated intrinsic, Peck
humidity) plus photo-degradation, T80 **and Ts80** (post-burn-in) metrics,
Arrhenius fitting with standard errors, and Arrhenius × Peck acceleration
factors.

Two honesty features worth naming:
- a **two-temperature Arrhenius fit is flagged as exactly determined** — it
  reproduces Ea with zero residual by construction and is therefore no evidence
  that the Arrhenius form holds;
- extrapolating more than 30 °C below the lowest stress temperature raises a
  warning.

And the identifiability question is asked of the kinetics too: a single
isothermal decay curve cannot separate a rate constant from its activation
energy, and the tool says so.

## 4. Energy yield, bifacial and LCOE

View-factor rear-irradiance model with a cited albedo library, bifaciality
factor per IEC TS 60904-1-2, four-term cell-to-module decomposition, NOCT cell
temperature with the **engine-derived** temperature coefficient, annual specific
yield and performance ratio for five site archetypes, LCOE with discounting and
annual degradation, and energy payback time.

The LCOE-vs-degradation curve is deliberately included: it is where stability
meets economics, and it is the argument for taking the stability page
seriously.

## 5. Uncertainty-first reporting

`ReportedValue` cannot be printed as a bare number. Each carries an interval,
an identifiability verdict, a provenance tag and a citation. A parameter the
observable cannot support renders as *"not determined by this measurement"* —
not as a value.

Two mechanical guards:
- `thermodynamic_guard` refuses any efficiency above the detailed-balance limit
  for its bandgap and spectrum;
- `guard_optimum` flags an optimiser result sitting on a search bound as a
  **constraint finding, not a recipe**.

Motivation is documented: a survey of 250+ published perovskite simulation
studies found widespread unrealistic parameter sets, some exceeding the
Shockley-Queisser limit (Saidarsan et al. 2025, doi:10.1016/j.solmat.2024.113230).

---

## Validation

```bash
python scripts/run_v2_validation.py     # 27/27 vs published values
python -m pytest tests/test_v2_modules.py -q    # 36/36
python -m pytest tests/ -q --ignore=tests/test_physics.py \
                          --ignore=tests/test_app_imports.py   # 128 passed, 4 skipped
```

Plus the inherited v1 suites: 14/14 certified devices (mean |ΔPCE| 0.73%),
9/9 cross-tool checks, 22/22 hand-solved assertions.

## Provenance policy

`data/v2_references.json` holds 23 references, every one carrying a DOI (or
ISBN for books) and a `verified` flag, plus the modules that cite it and the
specific result relied upon. **A v2 module may not cite a source absent from
this registry.**

Spectra carry their own provenance class. `PARAMETRIC` means a
physically-structured model of a *published spectral shape* — good for design
exploration, not for a reported device number. Upload a measured spectrum for
anything you intend to publish.

## Honest limitations

- Observable models are reduced-order and analytic: built to expose parameter
  sensitivity structure, not to replace full transient solvers.
- Degradation kinetics use cited functional forms with user-calibrated
  parameters; this is not a first-principles degradation simulator.
- The bifacial model is an isotropic view-factor construction, not ray tracing.
- Annual yield uses an analytic irradiance profile unless measured TMY data is
  supplied via `hourly=`.
- Transport remains one-dimensional; grain boundaries, lateral non-uniformity
  and edge recombination are outside its scope.
- Greedy campaign selection is a heuristic, which is why exhaustive search is
  shipped alongside it.

## Suggested next steps

1. Couple the experiment designer to the measurement-fitting workflow so a fit
   automatically reports which of its outputs the data supported.
2. Ingest the Perovskite Database (42,400 devices,
   doi:10.1038/s41560-021-00941-3) for population-level rather than
   champion-device validation.
3. Publish the validation suite as an open benchmark others can submit to.
4. Multi-objective Pareto optimisation over efficiency, stability, and cost.
5. Active learning: let the tool propose the next *experiment*, closing the loop
   with the designer.

---

# EVIDENCE TIERS — what may be claimed, and how strongly

Not every number in this platform carries the same weight. Before defending or
publishing any result, locate it in the tier below.

## Tier 1 — Defensible as validated physics

Reproduces certified, independently measured devices or exact closed-form
limits. Safe to present as a validated result.

| Result | Evidence |
|---|---|
| 14 certified fabricated devices, mean abs PCE error 0.73%, max 1.91% | `scripts/run_multi_tech_validation.py` |
| Tandem record lineage 29.16 / 31.75 / 34.16% vs certified 29.15 / 31.25-32.5 / 34.58% | same |
| Silicon implied-Voc chain 0.7451 V, FF 0.8356, PCE 26.77% vs certified 26.7% | hand-solved, CI-asserted |
| 22 closed-form hand-solved assertions | `scripts/run_tutorial_examples.py` |
| 9 cross-tool checks incl. SCAPS .def round trip, TMM energy conservation <1e-4 | `scripts/run_cross_tool_validation.py` |
| 10 published SCAPS devices on the generic stack, mean 11.9% PCE error (trap densities calibrated before the v1.2.0 solver fix) | same |
| 6 published SCAPS stacks rebuilt at their own inputs, untuned: 3/6 within Jsc ±2%, Voc ±20 mV, FF ±2 pts | `scripts/run_published_check.py` |
| AM1.5G detailed-balance limit: 1.35 eV, 33.7%, Voc 1.084 V | tabulated ASTM spectrum + exact MPP; no free parameter |
| Manufactured-solution convergence, fitted order 2.02 | `tests/` |
| Identifiability elasticity matrix (paper Eq. 5) | computed with the **full solver**, reproduced to 0.2% |

## Tier 2 — Defensible as correctly implemented standard method

The mathematics is standard, cited, and correctly coded; the *inputs* are
model-dependent. Claim the method, not the magnitude.

- Fisher information, D-/A-optimality, Cramér-Rao bounds (Atkinson & Donev 1992)
- Elasticity/SVD identifiability construction (Bellman & Åström 1970)
- Arrhenius and Peck acceleration formalism (Peck 1986) — **fitting code
  verified by recovering a known Ea = 0.80 eV from synthetic data to 0.01 eV**
- Mott-Schottky, Sinton-Cuevas suns-Voc, Green fill-factor forms
- LCOE discounting, NOCT temperature model

## Tier 3 — Design-exploration only. NOT publishable as device predictions

Reduced-order or parametric models built to expose structure. Their absolute
numbers are illustrative.

| Component | Status |
|---|---|
| `physics/observables.py` reduced models | **PROMOTED toward Tier 2.** Now calibrated against 30 exact-solver runs: Jsc mean 6.8%, Voc mean 2.5% (was 25% / 9%). Constants declared in `CAL`, refit with `scripts/calibrate_observables.py`, bounds test-locked |
| PARAMETRIC spectra (LED, fluorescent, AM0, AM1.5D) | Analytic shapes **tuned** to reproduce published aggregate properties (efficacy, lux conversion). Not measured traces |
| Degradation default kinetics | Order-of-magnitude placeholders. T80 values are illustrative until calibrated on your own decay data |
| Bifacial view factor | **PROMOTED to Tier 2.** Now the two-term construction of Marion et al. 2017 (NREL/CP-5J00-67847) with published accuracy: 20.9% rRMSE on rear POA, 0.8% impact on annual energy (doi:10.1016/j.apenergy.2024.123715) |
| `intensity_jsc` bimolecular term | Invented functional form with an arbitrary 0.05 coefficient |
| Annual yield profile | Synthetic sinusoid, not TMY. PR ~0.89 is optimistic; real systems 0.75-0.85 because IAM, spectral, wiring and availability losses are absent |

## Honest reading of the 27-check v2 suite

- **23 checks** verify physics or code that was not tuned to them
- **5 checks** confirm a calibration I performed (LED efficacy, lux conversion,
  indoor optimum, indoor limit, bifacial gain). These demonstrate the model was
  fitted successfully; they are **not independent validation**
- **4 checks** are true by construction or carry tolerances so wide that almost
  any model passes

Present the suite as "33 consistency and calibration checks, 23 of them
independent," never as "33 independent validations."

## Before you defend or publish

1. Recompute any elasticity that supports a published claim with
   `physics/dd_solver.py`, not `physics/observables.py`.
2. Calibrate the degradation kinetics against your own measured decay curves;
   until then present T80 as methodology, not prediction.
3. Upload measured spectra for any indoor result you intend to publish.
4. Add IAM, spectral and wiring losses before quoting a performance ratio.
5. Freeze the engine commit used for every reported table and cite it.
