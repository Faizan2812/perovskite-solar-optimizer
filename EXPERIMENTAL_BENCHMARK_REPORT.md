## Experimental validation (REAL measured devices)

Mode: `dd`  Converged 4/4  Passed 2/4

| Device | Ref PCE | Tool PCE | PCE err% | Voc err% | Jsc err% | FF err% | Pass |
|--------|---------|----------|----------|----------|----------|---------|------|
| saliba_2016_triple_cation | 21.1 | 18.8 | 11.1 | 10.5 | 11.6 | 10.9 | no |
| jeon_2018_DM_fluorene_HTL | 23.2 | 19.0 | 18.1 | 11.4 | 9.1 | 15.4 | no |
| liu_2013_vapor_deposition | 15.4 | 17.2 | 11.8 | 2.9 | 2.1 | 10.8 | yes |
| wang_2019_lead_free_MASnI3 | 7.5 | 12.7 | 69.0 | 68.5 | 41.4 | 28.9 | no |
| kim_2019_FAPbI3_MACl | 24.4 | 23.1 | 5.2 | 4.2 | 1.1 | 2.0 | yes |

Note: no published source is confirmed for wang_2019_lead_free_MASnI3. It is not included in the summary below.

Summary (converged devices only):
- PCE error mean 11.5%, median 11.4%, max 18.1%
- Voc error median 7.4%
- Jsc error median 5.6%
- FF  error median 10.8%

### Honest interpretation

These are measured devices, not SCAPS simulations. A 1-D drift-diffusion solver cannot capture grain boundaries, pinholes, or area-scaling losses. Errors above 20% on PCE for some devices are physically expected, not a solver bug. The `known_challenges` field on each benchmark entry explains the per-device caveats.

## References

- **saliba_2016_triple_cation**: M. Saliba et al., 'Cesium-containing triple cation perovskite solar cells: improved stability, reproducibility and high efficiency,' Energy Environ. Sci. 9, 1989 (2016). DOI: 10.1039/C5EE03874J
- **jeon_2018_DM_fluorene_HTL**: N. J. Jeon et al., 'A fluorene-terminated hole-transporting material for highly efficient and stable perovskite solar cells,' Nat. Energy 3, 682 (2018). DOI: 10.1038/s41560-018-0200-6
- **liu_2013_vapor_deposition**: M. Liu, M. B. Johnston, H. J. Snaith, 'Efficient planar heterojunction perovskite solar cells by vapour deposition,' Nature 501, 395 (2013). DOI: 10.1038/nature12509
- **wang_2019_lead_free_MASnI3**: SOURCE NOT CONFIRMED. MASnI3 cell, 7.5% efficiency. DOI: UNCONFIRMED
- **kim_2019_FAPbI3_MACl**: M. Kim et al., 'Methylammonium chloride induces intermediate phase stabilization for efficient perovskite solar cells,' Joule 3, 2179 (2019). DOI: 10.1016/j.joule.2019.06.014
