"""
scripts/run_experimental_benchmark.py
======================================
Compare the drift-diffusion solver with fabricated, measured cells and write
EXPERIMENTAL_BENCHMARK_REPORT.md and validation_report/experimental_results.json.

These are laboratory cells, not SCAPS results. Cells without a confirmed
published source are simulated and listed, but not included in the averages.
See docs/VALIDATION.md for how to read the errors.
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.experimental_benchmark import (                    # noqa: E402
    _load_benchmarks, format_markdown_report, run_experimental_benchmark)


def update_benchmarks_tab(results, summary) -> None:
    """Store the averaged cells in the file that the Benchmarks tab displays."""
    entries = {b["id"]: b for b in _load_benchmarks()["benchmarks"]}
    devices = []
    for k, r in enumerate([r for r in results if r.source_confirmed], 1):
        b = entries[r.benchmark_id]
        s, m = b["stack"], b["measured"]
        call = (f"f(HTL_DB['{s['htl']}'],PEROVSKITE_DB['{s['absorber']}'],ETL_DB['{s['etl']}'],"
                f"{s['d_htl_nm']},{s['d_abs_nm']},{s['d_etl_nm']},{s['Nt_cm3']:.0e},{s['T_K']},mode='dd')")
        note = " ".join(b.get("known_challenges_for_1D_solver", []))
        if not r.jv_values_checked:
            note += " The measured Voc, Jsc and FF have not been checked against the full paper."
        devices.append({
            "id": f"E{k}", "reference_text": r.citation, "reference_id": r.benchmark_id,
            "doi": r.doi, "url": f"https://doi.org/{r.doi}", "verified": True,
            "stack": b["stack_description"],
            "measured_pce": m["PCE_percent"], "our_pce": round(r.predicted_PCE, 2),
            "measured_voc": m["Voc_V"], "our_voc": round(r.predicted_Voc, 3),
            "measured_jsc": m["Jsc_mA_cm2"], "our_jsc": round(r.predicted_Jsc, 2),
            "measured_ff": m["FF_fraction"], "our_ff": round(r.predicted_FF, 4),
            "pce_error_pct": round(r.error_PCE_pct, 1),
            "certified": "certified_PCE_percent" in m, "note": note.strip(),
            "provenance": {
                "how_to_verify": "Open the Database tab and look up the entries listed below. "
                                 "Then run the device in the DD Solver tab.",
                "absorber_db_key": s["absorber"], "etl_db_key": s["etl"], "htl_db_key": s["htl"],
                "modeling_note": s.get("composition_note", note.strip()),
                "reproduce_command": "python -c \"from physics.materials import *; from physics.device "
                                     f"import simulate_iv_curve as f; print({call}['PCE'])\"",
                "reproduce_in_app": f"Open the DD Solver tab. Select {s['absorber']}, {s['etl']} and "
                                    f"{s['htl']} with {s['d_abs_nm']} nm absorber thickness and a trap "
                                    f"density of {s['Nt_cm3']:.0e} cm-3. Run the J-V sweep.",
            }})
    errors = [d["pce_error_pct"] for d in devices]
    es = summary["error_stats"]["PCE_pct"]
    path = ROOT / "artifacts" / "benchmark_results.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["experimental"] = {"summary": {
        "n_devices": len(devices), "n_total": len(devices),
        "mean_pce_error_pct": round(es["mean"], 1), "median_pce_error_pct": round(es["median"], 1),
        "worst_pce_error_pct": round(es["max"], 1),
        "n_within_30pct": sum(e <= 30 for e in errors),
        "all_references_verified": True, "n_certified": sum(d["certified"] for d in devices),
        "interpretation_caveat": "A 1D solver does not include grain boundaries, pinholes or area "
                                 "scaling. The layer thicknesses and trap densities are partly assumed, "
                                 "so the predicted efficiencies are estimates.",
    }, "devices": devices}
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")


def main() -> int:
    t0 = time.time()
    results, summary = run_experimental_benchmark(mode="dd")
    text = format_markdown_report(results, summary)
    refs = ["", "## References", ""] + [f"- **{r.benchmark_id}**: {r.citation}. DOI: {r.doi}" for r in results]
    (ROOT / "EXPERIMENTAL_BENCHMARK_REPORT.md").write_text(text + "\n" + "\n".join(refs) + "\n", encoding="utf-8")
    out = ROOT / "validation_report" / "experimental_results.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "results": [asdict(r) for r in results]},
                              indent=2, default=float), encoding="utf-8")
    update_benchmarks_tab(results, summary)
    print(text)
    print(f"Done in {time.time() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
