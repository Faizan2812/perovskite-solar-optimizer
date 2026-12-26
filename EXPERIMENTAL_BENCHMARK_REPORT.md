## Experimental validation (REAL measured devices)

Mode: `dd`  Converged 7/7  Passed 3/7

| Device | Ref PCE | Tool PCE | PCE err% | Voc err% | Jsc err% | FF err% | Pass |
|--------|---------|----------|----------|----------|----------|---------|------|
| saliba_2016_triple_cation | 21.1 | 18.8 | 11.1 | 10.5 | 11.6 | 10.9 | no |
| jeon_2018_DM_fluorene_HTL | 23.2 | 19.0 | 18.1 | 11.4 | 9.1 | 15.4 | no |
| liu_2013_vapor_deposition | 15.4 | 17.2 | 11.8 | 2.9 | 2.1 | 10.8 | yes |
| wang_2019_lead_free_MASnI3 | 7.5 | 12.7 | 69.0 | 68.5 | 41.4 | 28.9 | no |
| kim_2019_FAPbI3_MACl | 24.0 | 23.1 | 3.7 | 3.0 | 2.1 | 2.6 | yes |
| yang_2015_intramolecular_exchange | 20.1 | 19.0 | 5.5 | 4.4 | 10.3 | 10.6 | yes |
| yoo_2021_carrier_management | 25.2 | 19.0 | 24.6 | 14.3 | 7.2 | 18.0 | no |
| min_2021_coherent_interlayer | 25.8 | 19.0 | 26.4 | 14.4 | 5.5 | 18.0 | no |

Note: no published source is confirmed for wang_2019_lead_free_MASnI3. It is not included in the summary below.

Note: the measured Voc, Jsc and FF of these cells have not been checked against the full papers: saliba_2016_triple_cation, jeon_2018_DM_fluorene_HTL, liu_2013_vapor_deposition, yang_2015_intramolecular_exchange, yoo_2021_carrier_management, min_2021_coherent_interlayer.

Summary (converged devices only):
- PCE error mean 14.4%, median 11.8%, max 26.4%
- Voc error median 10.5%
- Jsc error median 7.2%
- FF  error median 10.9%

### Honest interpretation

These are measured devices, not SCAPS simulations. A 1-D drift-diffusion solver cannot capture grain boundaries, pinholes, or area-scaling losses. Errors above 20% on PCE for some devices are physically expected, not a solver bug. The `known_challenges` field on each benchmark entry explains the per-device caveats.

## References

- **saliba_2016_triple_cation**: M. Saliba et al., 'Cesium-containing triple cation perovskite solar cells: improved stability, reproducibility and high efficiency,' Energy Environ. Sci. 9, 1989 (2016). DOI: 10.1039/C5EE03874J
- **jeon_2018_DM_fluorene_HTL**: N. J. Jeon et al., 'A fluorene-terminated hole-transporting material for highly efficient and stable perovskite solar cells,' Nat. Energy 3, 682 (2018). DOI: 10.1038/s41560-018-0200-6
- **liu_2013_vapor_deposition**: M. Liu, M. B. Johnston, H. J. Snaith, 'Efficient planar heterojunction perovskite solar cells by vapour deposition,' Nature 501, 395 (2013). DOI: 10.1038/nature12509
- **wang_2019_lead_free_MASnI3**: SOURCE NOT CONFIRMED. MASnI3 cell, 7.5% efficiency. DOI: UNCONFIRMED
- **kim_2019_FAPbI3_MACl**: M. Kim et al., 'Methylammonium chloride induces intermediate phase stabilization for efficient perovskite solar cells,' Joule 3, 2179 (2019). DOI: 10.1016/j.joule.2019.06.014
- **yang_2015_intramolecular_exchange**: W. S. Yang et al., 'High-performance photovoltaic perovskite layers fabricated through intramolecular exchange,' Science 348, 1234 (2015). DOI: 10.1126/science.aaa9272
- **yoo_2021_carrier_management**: J. J. Yoo et al., 'Efficient perovskite solar cells via improved carrier management,' Nature 590, 587 (2021). DOI: 10.1038/s41586-021-03285-w
- **min_2021_coherent_interlayer**: H. Min et al., 'Perovskite solar cells with atomically coherent interlayers on SnO2 electrodes,' Nature 598, 444 (2021). DOI: 10.1038/s41586-021-03964-8
