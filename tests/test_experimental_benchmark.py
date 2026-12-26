"""The laboratory-cell comparison must average only cells with a confirmed source."""


def test_unsourced_cells_are_listed_but_not_averaged():
    from utils.experimental_benchmark import run_experimental_benchmark
    results, summary = run_experimental_benchmark(mode="dd")
    used = [r for r in results if r.source_confirmed]
    assert len(results) == 5 and summary["n_total"] == len(used) == 4
    assert [x["id"] for x in summary["excluded"]] == ["wang_2019_lead_free_MASnI3"]
    mean = sum(r.error_PCE_pct for r in used) / len(used)
    assert abs(summary["error_stats"]["PCE_pct"]["mean"] - mean) < 1e-9
