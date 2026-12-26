# Changelog

## 1.3.4 (2026-12-26)

### Fixed
- **All seven laboratory cells checked against their papers.**
  - Yang 2015: best cell 20.2% (it was 20.1%, the certified value), FF 0.775,
    absorber 500 nm (it was 600 nm) and a PTAA hole layer.
  - Saliba 2016: mesoporous cell, Jsc 23.5 mA/cm2 and FF 0.783 from Figure 5a.
    The area of 0.16 cm2 and the certification note had no support in the main
    text and were removed.
  - Yoo 2021 and Min 2021: exact Voc, Jsc and FF.
  - Jeon 2018 and Liu 2013: values confirmed, cell areas corrected.
- The mean efficiency error is 14.6% (it was 14.4%). The largest is still 26.4%.
- The note on the Spiro-OMeTAD electron affinity now also gives the hole level
  of 5.22 eV reported by Jeon 2018.

## 1.3.3 (2026-12-26)

### Changed
- **One laboratory-cell comparison.** The script and the Benchmarks tab used two
  different sets of four cells. Both now use the same seven cells: Saliba 2016,
  Jeon 2018, Liu 2013, Kim 2019, Yang 2015, Yoo 2021 and Min 2021. The mean
  efficiency error is 14.4% and the largest is 26.4% (Min 2021).
- `scripts/run_experimental_benchmark.py` also updates the Benchmarks tab, and a
  test checks that the two agree.
- The Saliba 2016 cell on the tab was modelled as MAPbI3. It now uses FAPbI3, as
  in the script, and its error is 11.1% (it was 13.8%).
- Each cell states whether its measured Voc, Jsc and FF were checked against the
  full paper. So far this is done only for Kim 2019.

## 1.3.2 (2026-12-26)

### Fixed
- **Kim 2019 laboratory cell corrected after a check against the paper**
  (10.1016/j.joule.2019.06.014). The best cell has an efficiency of 24.02%,
  1.130 V and 25.92 mA/cm2 on a mesoporous TiO2 layer, with an area of
  0.0804 cm2. The file held 24.4%, 1.144 V, 26.17 mA/cm2 and an SnO2 layer.
  The fill factor of 0.820 is calculated from these values.
- The four laboratory cells now have a mean efficiency error of 11.2% (it was
  11.5%). The largest error is still 18.1%.
- The result depends on the assumed trap density. The Kim cell uses 1e14 cm-3
  and the other three use 1e15 cm-3. With 1e15 for all four cells the mean
  error is 15.6% and the largest is 21.4%.
- The documentation no longer says that two of the simulated cells are
  certified. The papers of Jeon and Kim report certified efficiencies (22.6%
  and 23.48%) next to the best cells that are compared here.
- **Stored laboratory cells on the Benchmarks tab.** The efficiency of the
  Min 2021 cell is 25.8% (certified 25.5%), and the file held 25.7%. The number
  of devices and the median in the summary were wrong and are corrected. The
  commands that repeat the results now work. This set also contains the record
  cells of Yoo 2021 and Min 2021, whose errors are 24.6% and 26.4%. The mean of
  all seven different laboratory cells in the tool is 14.4%.

## 1.3.1 (2026-12-26)

### Fixed
- **Wrong references corrected** after every DOI was compared with its Crossref
  title.
  - Correct DOI given for: Xie 2025, Ernst 2024 (view factor and ray tracing),
    Wang 2024, dos Santos Rosa 2021, Im 2023, Steiner 2012, Euvrard 2021 and
    Bi 2016. The authors of the 2020 indoor photovoltaics review are Hou et al.
  - Values for MASnI3, FASnI3, CsSnI3, In2S3, SrCu2O2, PEDOT:PSS and the
    electron affinity of MAPbI3 now cite papers that report them.
- **Material values replaced.** 18 values had no confirmed source. 17 were
  replaced by published values, and the CsSnI3 doping (1e17 cm-3) was kept
  because Chung 2012 measured it. The FASnI3 absorption prefactor is derived
  from a measured coefficient and is marked LOW.
- **CsSnI3 mobilities corrected.** Chung 2012 measured a hole mobility of
  585 cm2/Vs, and the database held 58. The electron value was an estimate
  based on 58 and is now the published 1500 cm2/Vs.
- Results for cells that contain these materials change.
- **Laboratory-cell comparison.** The MASnI3 cell has no confirmed published
  source, so it no longer enters the averages. It is still simulated and listed.
  The four remaining cells have a mean error of 11.5% and a largest error of
  18.1%. With the published MASnI3 values the removed cell has an error of
  69.0%, and including it would give a mean of 23.0%.
- `scripts/run_experimental_benchmark.py` runs again (it called a function that
  does not exist).
- The certified efficiency of the Kim 2019 cell is 23.48% (it was 23.7%).

### Changed
- The app no longer states that every reference is verified.

- **Transport-layer values cited to Hossain 2022.** 13 values differ from the
  tables in that paper. No number was changed.
  - The electron affinity (2.05 eV) and both mobilities of Spiro-OMeTAD now cite
    Srivastava 2024, which reports them. Schulz 2014 supports the hole level.
  - The other 10 values (NiO, CuSCN, PEDOT:PSS, TiO2, ZnO and C60) are marked
    LOW as model inputs without a confirmed source. `REFERENCE_AUDIT.md` lists
    them.
  - With the 2.2 eV of Hossain 2022 the scores of absorber mobility and trap
    density in the baseline cell fall below the cutoff of 0.05. The band gap and
    thickness scores change by less than 7%.

## 1.3.0 (2026-12-26)

### Added
- **Identifiability check with the full solver** (`physics/identifiability.py`,
  first tab of the Experiment Designer page). It calculates the score of six
  absorber properties for a light J-V curve from 13 drift-diffusion simulations.
- **Strictly converged solver** (`physics/dd_strict.py`). A voltage point is
  accepted only when the current is uniform across the device to 1e-4 mA/cm2.
  The discrete equations are those of `physics/dd_solver.py`, which is unchanged.
- `tests/test_identifiability.py`, which checks the scores of three reference
  designs.
- `LICENSE` file (MIT, as already declared in `pyproject.toml`).

### Changed
- The planning tabs of the Experiment Designer page are now labelled as
  simplified models, and they no longer give a verdict for a light J-V curve
  alone. The simplified model gave mobility a score of 0.36 and the verdict
  "recoverable" for a cell where the full solver gives 0.06.

## 1.2.1 (2026-12-25)

### Fixed
- **Target scaling in the Bayesian optimiser** (`ai/optimizer.py`). The
  Gaussian process assumes targets with mean 0 and unit variance, but
  efficiencies lie near 20 %, so the search was misled. Targets are now
  standardised before the fit and predictions are transformed back.
- Effect, measured on a four-variable perovskite design search with the
  drift-diffusion solver (40 simulations, 5 repeats, distance from the best
  known efficiency in percentage points): 1.2.0 optimiser 0.258, random search
  0.148, 1.2.1 optimiser 0.038.
- The physics solver and all validation results are unchanged.

### Added
- `tests/test_optimizer_scaling.py`, which fails with the 1.2.0 optimiser.

## 1.2.0 (2026-12-22)

### Fixed
- **Heterojunction density-of-states term in the Scharfetter-Gummel fluxes**
  (`physics/dd_solver.py`). The Bernoulli arguments now include
  Δln Nc (electrons) and Δln Nv (holes) between neighbouring nodes. Without
  them, quasi-Fermi levels jumped by kT ln(N1/N2) at every interface where Nc
  or Nv changes. On the ITO/TiO2/CsPbI3/CBTS/Au cell the jumps were 0.10 eV,
  and a spurious dark current flowed at V = 0. Devices whose layers share Nc
  and Nv are unaffected (identical results).
- Effect on existing benchmarks, reported without re-tuning:
  - SCAPS-reference suite (10 devices, generic stack, trap densities
    calibrated before the fix): mean PCE error 11.9%, worst 19.7%
    (previously 0.7% and 2.0%). `artifacts/benchmark_results.json` and
    `BENCHMARK_REPORT.md` are regenerated, and keep the old value per device.
  - CdTe baseline (constants calibrated before the fix): PCE error 4.5%
    (previously 0.02%). The out-of-sample band C2 is still met.
  - Certified devices 14/14, cross-tool 9/9, worked examples 22/22 and the
    v2 validation 33/33 are unchanged.

### Added
- **Metal work-function contacts** in the drift-diffusion solver:
  `contact_bc`, `metal_contact_bc` and `doped_fermi_work_function`, used
  through `solve_dd(..., contacts=...)` and `jv_sweep(..., contacts=...)`.
  The default stays ohmic. A metal contact at the doped Fermi level reproduces
  the ohmic result exactly.
- **Published Data Check** (`physics/published_validation.py`,
  `pages/13_Published_Data_Check.py`):
  - The nine CsPbI3 cells of Hossain et al., ACS Omega 7, 43210 (2022),
    doi:10.1021/acsomega.2c05912, are rebuilt from the paper's own input
    tables (`data/published_scaps_hossain2022.json`). The rebuild uses Au/ITO
    work-function contacts, interface defects as S = σ·v_th·N, and light
    through ITO and the ETL.
  - The simulated cells are compared with the SCAPS-1D (Table 4) and wxAMPS
    (Table 5) results with no parameter tuned. Against SCAPS-1D, 3 of 6
    pass (Jsc ±2%, Voc ±20 mV, FF ±2 pts), and Voc agrees within 12 mV for
    all 6.
  - Thickness identifiability: the elasticities d ln O / d ln d, the
    thickness score, and blind recovery of the absorber thickness from
    Jsc, Voc and FF (spline table, grid pre-scan and bounded search). A
    result at the edge of the search window is flagged, not reported as a
    value. Users can enter their own measured triple.
  - Live single-device runs, with the published contacts, interface defects
    and illumination switchable one at a time.
- `scripts/run_published_check.py` regenerates
  `artifacts/published_check_hossain2022.json` in about 10 min.
- `tests/test_published_validation.py` (16 tests): zero dark current and
  flat majority quasi-Fermi levels across DOS steps (these fail without the
  fix), the metal-to-ohmic contact reduction, data-file provenance, recovery
  on synthetic tables, the D2 published cell, and a staleness check of the
  stored result.

## 1.1.0

### Added

**Experiment design (`physics/experiment_design.py`, `physics/observables.py`)**
- Eight measurement modalities with cited physics and instrument-time costs
- Elasticity matrix, Fisher information, D- and A-optimality criteria
- Cramér-Rao lower bounds per parameter
- Next-measurement recommendation ranked by information gain per hour
- Greedy campaign planner under a time budget, audited against exhaustive search

**Multipurpose illumination (`physics/spectra_library.py`)**
- Seven spectra: AM1.5G, AM1.5D, AM0, three white LEDs (2700/4000/6500 K), fluorescent
- CIE 1931 photopic response, illuminance, luminous efficacy of radiation
- Detailed-balance limit and optimal bandgap per spectrum
- Spectral mismatch factor; measured-spectrum ingest with validation
- Explicit provenance classes: TABULATED / PARAMETRIC / MEASURED

**Stability (`physics/degradation.py`)**
- Nine ISOS protocol presets per the Khenkin consensus
- Burn-in + Arrhenius intrinsic + Peck humidity + photo-degradation kinetics
- T80 and Ts80 metrics; Arrhenius fitting with standard errors
- Arrhenius × Peck acceleration factors
- Identifiability analysis of the degradation kinetics themselves

**Field performance (`physics/bifacial.py`)**
- View-factor bifacial model with cited albedo library
- Four-term cell-to-module decomposition
- NOCT cell temperature; annual specific yield and performance ratio
- LCOE with discounting and degradation; energy payback time

**Reporting (`utils/reporting.py`)**
- `ReportedValue` / `Report`: interval + verdict + provenance + citation
- Thermodynamic guard rejecting super-detailed-balance efficiencies
- Boundary-optimum guard reporting constraint findings as such

**Interface**
- Four new pages: Experiment Designer, Multipurpose PV, Stability & Degradation,
  Energy Yield & Bifacial

**Validation & data**
- `scripts/run_v2_validation.py` — 27 checks against published values
- `tests/test_v2_modules.py` — 36 tests
- `data/v2_references.json` — 23 DOI-carrying verified references

### Fixed
- AM1.5G efficiencies were referenced to the truncated 1700 nm grid
  (947.4 W/m²) rather than the certified ASTM total (1000.37 W/m²), inflating
  every detailed-balance efficiency by 5.6%. Now referenced to the standard.
- Detailed-balance limit used Green's fill-factor approximation; replaced with
  exact maximum-power-point maximisation.
- `np.trapz` removal under NumPy 2.x.
- Deprecated `use_container_width` replaced with `width=` across all pages.
