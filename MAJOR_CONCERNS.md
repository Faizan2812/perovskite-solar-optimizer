# Major Concerns for Researcher Adoption — Assessment & Resolution

An honest audit of what solar-cell researchers (and journal reviewers) will
probe before trusting a simulation tool, what this tool now does about each
point, and what remains future work. Items marked ✅ are solved and tested in
this release; ⚠️ items are disclosed limitations with a stated workaround.

## 1. ✅ Optical rigor (the "Lumerical question")
**Concern**: the organic engine used calibrated Beer-Lambert-style optics; a
reviewer will ask whether results survive rigorous wave optics (interference),
i.e. the physics Lumerical STACK / planar FDTD computes.
**Resolution**: `physics/tmm.py` — a full complex-index transfer-matrix solver
(Pettersson 1999, DOI 10.1063/1.370757; Burkhard 2010, DOI
10.1002/adma.201000883). For planar stacks this is *the same coherent Maxwell
solution* commercial optical solvers produce; the published OPV optical
literature (Sievers 2006, Kotlarski 2008, Monestier 2007, Im 2023) is
TMM-based. Validated (9/9, `artifacts/validation_cross_tool.json`):
energy conservation to <1e-4, analytic Fresnel limit to machine precision,
the published P3HT:PCBM Jsc(L) interference structure (maxima 80/215 nm,
minimum 130 nm, 8.4→10.1 mA/cm²), the ~100 nm NFA optimum, and the certified
PM6:Y6 Jsc to 5.1% (published TMM-vs-experiment band: ~16% average, Rosa
2021). The organic engine now has `optics="tmm"` as an independent
cross-check path against its calibrated mode (4.4% mutual deviation).

## 2. ✅ Cross-tool verification (SCAPS-1D and peers)
**Concern**: "all results must be verified against SCAPS-1D, Lumerical and
similar tools."
**Resolution**: three-pillar strategy, all automated in
`scripts/run_cross_tool_validation.py`:
- **SCAPS-1D**: (a) the numerical cross-check against 10 published SCAPS
  device studies (mean PCE error 11.9%, worst 19.7% since the v1.2.0
  heterojunction fix; the per-device trap densities were calibrated before it
  and are kept unchanged) is re-asserted in every run, and the untuned
  Published Data Check rebuilds the published stacks at their own inputs
  (3/6 pass against SCAPS-1D); (b) `.def` import **and** export with a parameter-exact round-trip
  test, so any device here can be re-run in SCAPS by the reviewer themselves.
- **Lumerical-class optics**: item 1 above.
- **Internal redundancy**: independent code paths must agree (TMM vs
  calibrated organic optics; Richter-2012 vs Niewelt-2022 silicon
  recombination, 0.56% deviation) — the same consistency logic
  inter-comparison studies use.
One honest sentence researchers deserve: we validate against *published,
certified experimental devices first* (14/14 benchmarks, mean 0.73% PCE
error) and against *other tools second*, because tools can share systematic
errors while certified devices cannot.

## 3. ✅ Citation integrity
**Concern**: parameters without provenance are unusable in a paper.
**Resolution**: 37-entry reference registry
(`data/multi_technology_database.json`), every entry with DOI, confidence
tier, usage note and verification flag (21 cross-checked against the
Consensus academic index in audited builds); per-parameter provenance in the
material databases; a searchable 📚 References page with CSV export;
`tests/test_multi_technology.py::test_reference_registry_integrity` fails CI
if any benchmark cites an unregistered source.

## 4. ✅ Reproducibility
**Concern**: results that can't be regenerated are anecdotes.
**Resolution**: every number in the validation reports regenerates from two
commands (`run_multi_tech_validation.py`, `run_cross_tool_validation.py`)
writing versioned JSON artifacts; 58 automated tests; pinned
`requirements.txt`; CITATION.cff for citing the tool itself.

## 5. ⚠️ Model-class honesty (disclosed, by design)
- Organic: TMM optics + semi-empirical transport — no exciton/CT
  drift-diffusion (OghmaNano's specialty). Workaround: JSON export for
  OghmaNano cross-runs (`docs/INTEROPERABILITY.md`).
- Silicon: analytical implied-Voc engine, not 2/3-D FEM (Quokka/Sentaurus);
  captures wafer/passivation/optics/resistive physics, not busbar geometry.
- Tandem luminescent coupling: modeled (reduced one-pass, steiner_2012_apl), not a self-consistent emission calculation.
- TMM: planar coherent stacks only; textured/nanostructured light trapping
  needs true 3-D FDTD — the one genuinely Lumerical-exclusive regime, stated
  rather than imitated.
- n,k data for organic blends carries ±5-10% batch spread (Kerremans 2020);
  the PM6:Y6 table sits within that spread.

## 6. Roadmap status (reconciled with the current release)

Items previously listed here that are now SHIPPED and verified:
- ✅ Energy yield for all four technologies — page 7 ☀️ tab, engine-derived
  temperature coefficients, NOCT model (skoplaki_2009_solen). Remaining
  refinement: measured/TMY spectra instead of clear-sky profiles.
- ✅ Stability tools — page 7 ⏳ tab: reduced-order scan-rate hysteresis
  (richardson_2016_ees) and Arrhenius T80 projection per ISOS
  (khenkin_2020_natenergy). Full transient ion-electron solver remains.
- ✅ Luminescent coupling in 2T tandems — `lc_eta` in physics/tandem.py
  (steiner_2012_apl; magnitude anchor jager_2020_solrrl).
- ✅ Public benchmark-submission workflow — CONTRIBUTING.md + PR template
  with provenance checklist; CI runs all suites on every PR.
- ✅ Measured n,k upload (ellipsometry CSV) into the TMM database —
  `physics/tmm_custom.py` + upload control in the organic 🌊 TMM tab;
  uploaded materials are validated (range coverage, physicality) and
  solved with the same energy-conservation guarantee as built-ins.

Still genuinely open (none affects current validated claims): TMY/spectral
energy yield, transient hysteresis solver, EQE ingestion for the fitting
workflow, native organic exciton transport (delegated to OghmaNano),
public PyPI/hosted deployment.

## Path to Adoption — prioritized roadmap

What remains between this tool and being the default 1-D solar-cell
simulator, ordered by adoption impact. ✅ items in this section were closed
in the current release.

**Tier 1 — physics gaps (scientific leadership).**
(1) PARTIALLY ✅ Stability toolset shipped (page 7 ⏳): reduced-order
scan-rate hysteresis index with the transient-solver limits of Richardson
2016 (richardson_2016_ees) and Arrhenius T80 projection per the ISOS
consensus (khenkin_2020_natenergy) — both disclosed as model classes.
HONESTLY REMAINING: the full transient ionic-electronic drift-diffusion
solver and mechanistic degradation kinetics. (2) ✅ Energy yield across all
four technologies (page 7 ☀️): ENGINE-DERIVED temperature coefficients
(the implementation surfaced and fixed a real bug — silicon ni was pinned
at its 300 K value; now Misiakos-Tsamakis ni(T) anchored to Altermatt at
300 K), NOCT cell-temperature model per Skoplaki 2009
(skoplaki_2009_solen). Disclosed simplifications: clear-sky profiles,
linear-in-G, no spectral correction. (3) ✅ Luminescent coupling in 2T
tandems (lc_eta in physics/tandem.py): Steiner-Geisz excess-recombination
formulation (steiner_2012_apl), magnitude anchored by Jäger 2020
(jager_2020_solrrl); disclosed as a one-pass reduced model.
(4) REMAINING BY DESIGN: native exciton/CT organic transport stays
delegated to OghmaNano via the JSON bridge.

**Tier 2 — the validation opportunity.**
(5) ✅ Measurement fitting with honest uncertainty: `utils/measurement_fit.py`
+ the 📈 Fit-measured-J-V tab (page 7) — exact Lambert-W single-diode model,
multi-start least squares, bootstrap confidence intervals on every
parameter, and a non-uniqueness report that flags degenerate pairs (J₀↔n)
instead of hiding them. Verified by blind recovery of known synthetic
devices within the reported intervals (tests/test_measurement_fit.py). This
addresses the daily task the fitting literature performs without
uncertainty (Saidarsan 2025). ✅ EXTENDED: joint light + dark J-V fitting shipped
(fit_measured_jv(V, J, V_dark=, J_dark=)) — the dark branch pins (J0, n),
verified to tighten the ideality-factor confidence interval while
recovering ground truth. Remaining: EQE ingestion and chaining into the
drift-diffusion inverse workflow for device-level parameters.
(6) "Typical-device" validation bands alongside the record benchmarks.

**Tier 3 — adoption engineering.**
(7) ✅ pip-installable (pyproject.toml, `pip install .`) and Dockerfile;
REMAINING: publishing to the public PyPI index and a hosted instance
(require accounts/infrastructure outside the repository). (8) ✅ GitHub
Actions workflow running pytest + all three validation suites on every
push/PR, CONTRIBUTING.md, and a benchmark PR template with a provenance
checklist. (9) ✅ docs/API.md with per-technology examples that are
EXECUTED by tests/test_api_examples.py on every CI run.

**Tier 4 — scope honesty (manage, don't solve).**
(10) 2/3-D geometry stays out of scope; the strategy is deeper export
bridges (Quokka, FDTD), not competing with TCAD.
