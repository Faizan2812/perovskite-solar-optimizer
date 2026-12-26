"""The full-solver identifiability check must reproduce the published study."""
import numpy as np
import pytest

from physics.identifiability import PARAMS, identifiability_check
from physics.materials import ETL_DB, HTL_DB, PEROVSKITE_DB

# Reference values of the identifiability study: Spiro-OMeTAD 150 nm / absorber /
# SnO2 50 nm, trap density 1e14 cm-3. Order: E_g, d, mu, N_t, eps_r, N_A.
CASES = {
    ("MAPbI3", 500.0): ([2.6306, 0.2704, 0.0604, 0.0675, 0.0126, 0.00012], 49.8),
    ("MAPbBr3", 500.0): ([5.268, 0.813, 0.243, 0.277, 0.041, 0.000], 55.8),
    ("MAPbI3", 250.0): ([2.706, 0.508, 0.033, 0.032, 0.002, 0.000], 63.5),
}


@pytest.fixture(scope="module")
def results():
    return {k: identifiability_check(HTL_DB["Spiro-OMeTAD"], PEROVSKITE_DB[k[0]],
                                     ETL_DB["SnO2"], 150.0, k[1], 50.0, 1e14)
            for k in CASES}


@pytest.mark.parametrize("case", list(CASES))
def test_scores_match_reference(results, case):
    scores, cond = CASES[case]
    assert np.allclose(results[case].scores, scores, atol=1e-3)
    assert abs(results[case].condition_number - cond) < 0.2


def test_baseline_outputs_and_count(results):
    r = results[("MAPbI3", 500.0)]
    assert np.allclose(r.outputs, [24.1027, 1.1650, 0.7878], atol=2e-4)
    assert r.n_simulations == 13


def test_verdicts(results):
    v = {row["parameter"]: row["verdict"]
         for row in results[("MAPbI3", 500.0)].table()}
    assert v == {"E_g": "recoverable", "d": "recoverable", "N_t": "marginal",
                 "mu": "marginal", "eps_r": "not recoverable",
                 "N_A": "not recoverable"}


def test_lower_noise_makes_permittivity_recoverable(results):
    rows = {r["parameter"]: r for r in results[("MAPbI3", 500.0)].table(noise=0.001)}
    assert rows["eps_r"]["verdict"] == "recoverable"
    assert rows["N_A"]["verdict"] == "not recoverable"
    assert set(rows) == set(PARAMS)
