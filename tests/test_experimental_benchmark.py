"""The laboratory-cell comparison must average only cells with a confirmed source."""


def test_unsourced_cells_are_listed_but_not_averaged():
    from utils.experimental_benchmark import run_experimental_benchmark
    results, summary = run_experimental_benchmark(mode="dd")
    used = [r for r in results if r.source_confirmed]
    assert len(results) == 8 and summary["n_total"] == len(used) == 7
    assert [x["id"] for x in summary["excluded"]] == ["wang_2019_lead_free_MASnI3"]
    mean = sum(r.error_PCE_pct for r in used) / len(used)
    assert abs(summary["error_stats"]["PCE_pct"]["mean"] - mean) < 1e-9


def test_benchmarks_tab_shows_the_same_cells_and_errors():
    import json
    from pathlib import Path
    from utils.experimental_benchmark import run_experimental_benchmark
    results, summary = run_experimental_benchmark(mode="dd")
    path = Path(__file__).parent.parent / "artifacts" / "benchmark_results.json"
    exp = json.loads(path.read_text(encoding="utf-8"))["experimental"]
    stored = {d["doi"].lower(): d["pce_error_pct"] for d in exp["devices"]}
    used = [r for r in results if r.source_confirmed]
    assert len(stored) == len(used)
    for r in used:
        assert abs(stored[r.doi.lower()] - r.error_PCE_pct) < 0.1
    assert abs(exp["summary"]["mean_pce_error_pct"] - summary["error_stats"]["PCE_pct"]["mean"]) < 0.1
