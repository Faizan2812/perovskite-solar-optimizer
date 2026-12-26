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
    format_markdown_report, run_experimental_benchmark)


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
    print(text)
    print(f"Done in {time.time() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
