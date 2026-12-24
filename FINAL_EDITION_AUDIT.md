# Final Researcher Edition — Feature Audit

An explicit record of what was removed to converge the tool on the features
solar-cell researchers actually use, and why. Nothing removed here deletes a
validated capability; engines, databases and tests are intact.

## Removed pages (not researcher-essential)

| Removed | Rationale | What remains |
|---|---|---|
| Conditional-PINN showcase page | A neural-network training/inspection demo; researchers need design answers, not surrogate training curves. | The surrogate itself powers **Inverse Design** (page 6) internally, with its three-part verification (held-out FDM comparison, analytic anchors, forward re-simulation of every candidate) and its metrics artifact. |
| Optimizer-benchmark page | Algorithm-vs-algorithm racing is optimization methodology, not a photovoltaics workflow. | The **DE optimizer with sensitivity ranking** stays on every technology page; the benchmark harness and its artifacts remain in `utils/`/`artifacts/` for anyone who wants the evidence, regression-tested. |
| CdTe technology page | Outside the four converged families (perovskite, tandem, organic, silicon). | **CdTe, CdS and related materials remain in the database** and in the main workbench's stack builder; the CdTe engine, its community-baseline calibration and its peer-reviewed out-of-sample check stay in `physics/cdte.py` with tests. |

## Removed documents

Version-history narratives (regeneration reports, historical audits, the
release-notes sections of the README). The README now describes capabilities
and validation status only. `docs/USER_GUIDE.md` now points at the current
tutorial and manual.

## Final page structure

Main workbench + 1 Advanced Physics · 2 Validation & Benchmarks ·
3 Silicon · 4 Organic · 5 Tandem Designer · 6 Inverse Design ·
7 Datasets & Interop · 8 References Library.

## Reference audit performed with this edition

* Registry-integrity test: PASS (every benchmark cites a registered
  reference; every registry DOI well-formed).
* Two previously DOI-less entries resolved: the Gloeckler-2003 CdTe baseline
  is a genuinely DOI-less conference proceedings and is documented as such
  with a stable archive URL; the DOI-less *preprint* previously used as the
  CdTe out-of-sample band was **replaced** by a peer-reviewed, DOI-backed,
  Consensus-verified source (Zyoud et al., Crystals 11, 1454 (2021),
  DOI 10.3390/cryst11121454) and the sanity band re-derived from it —
  no unreviewed source anchors any validation claim.
* Consensus-verified references in the registries after this audit: 61 of 74.
  Unverified entries carry canonical DOIs and are labeled by confidence tier
  in the References Library — labels are data, never hidden.


## Layer-by-layer material selection (added in this edition)

All three non-perovskite technologies now offer the same select-materials-per-layer
workflow as the perovskite workbench, governed by `physics/layer_library.py`:
silicon front/rear passivation-contact stacks with per-layer J₀/Rs budgets,
organic interlayer/electrode selection through the cited-n,k TMM solver, and
tandem interconnect selection (ITO RJ — Al-Ashouri 2020; nc-Si:H RJ — Sahli
2018, Nat. Mater., Consensus-verified and added to the registry; 2025-class —
Jia 2025). The authenticity contract: component values sit inside published
ranges, stack totals must reconstruct the certified record devices
(`tests/test_layer_library.py`, 13 tests), and any combination no published
device has demonstrated is flagged EXTRAPOLATED in the UI rather than
presented as benchmarked.
