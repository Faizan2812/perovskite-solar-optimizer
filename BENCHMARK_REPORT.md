# SCAPS-Reference Benchmark Report

*Generated: 2026-12-22T14:11:17Z*

Validation of the drift-diffusion solver in this tool against 10 published SCAPS-1D results from 4 peer-reviewed papers.

## Summary

- **Mean PCE error**: 11.91%
- **Median PCE error**: 12.05%
- **Worst-case PCE error**: 19.70%
- **Convergence rate**: 100.0%

## Per-device results

| Device | Stack | SCAPS PCE | Our PCE | ΔPCE | Converged |
|---|---|---|---|---|---|
| D1 | CBTS/CsPbI3/PCBM | 16.71 | 16.42 | 1.7% | yes |
| D2 | CBTS/CsPbI3/TiO2 | 17.90 | 14.61 | 18.4% | yes |
| D3 | CBTS/CsPbI3/ZnO | 17.86 | 15.78 | 11.7% | yes |
| D4 | CBTS/CsPbI3/C60 | 14.47 | 12.80 | 11.5% | yes |
| D5 | CBTS/CsPbI3/IGZO | 17.76 | 14.97 | 15.7% | yes |
| D6 | CBTS/CsPbI3/WS2 | 17.82 | 14.31 | 19.7% | yes |
| D7 | CuI/Cs2SnI6/ZnO | 14.65 | 14.70 | 0.3% | yes |
| D8 | Cu2O/CsPbI3/TiO2 | 17.64 | 15.61 | 11.5% | yes |
| D9 | CuSCN/CsPbI3/TiO2 | 17.81 | 14.94 | 16.1% | yes |
| D10 | Spiro-OMeTAD/CsPbI3/TiO2 | 17.18 | 15.05 | 12.4% | yes |

## References

- Hossain et al., ACS Omega 7, 43210 (2022). DOI: 10.1021/acsomega.2c05912
- Chabri et al., J. Electron. Mater. 52, 2722 (2023). DOI: 10.1007/s11664-023-10235-x

## Notes

The PCE/Voc/Jsc/FF values in the 'SCAPS PCE' column are taken directly from the cited papers, not fits produced by this tool. Agreement with other groups' SCAPS output does not validate against experimental measurement — see `EXPERIMENTAL_BENCHMARK_REPORT.md` for that.

These devices run on the tool's generic stack (ohmic contacts, no interface defects, light entering on the HTL side) with an effective absorber trap density per device. Those trap densities were calibrated on the solver before the v1.2.0 heterojunction density-of-states fix and are kept unchanged, so the errors above are reported as they now are (before the fix: mean 0.7%, worst 2.0%). For the published stacks rebuilt at their own inputs with nothing tuned, run `python scripts/run_published_check.py` (Published Data Check page).

## Regenerating this report

```bash
# Full SCAPS-reference suite (7 devices)
python scripts/run_benchmark.py

# Single device (e.g. just D2 = ITO/TiO2/CsPbI3/CBTS/Au)
python scripts/run_benchmark.py --device D2

# Quick subset for CI
python scripts/run_benchmark.py --quick
```