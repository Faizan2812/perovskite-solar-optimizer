#!/usr/bin/env python3
"""
run_published_check.py -- regenerate artifacts/published_check_hossain2022.json,
which the "Published Data Check" page shows.

For the nine CsPbI3 cells of Hossain et al., ACS Omega 7, 43210 (2022),
doi:10.1021/acsomega.2c05912:
  1. contact-model consistency check (metal contacts at the doped Fermi levels
     give back the ohmic result)
  2. simulated Jsc, Voc, FF, PCE at the published inputs against Table 4
     (SCAPS-1D) and Table 5 (wxAMPS), and against the PCE in the text for D8, D9
  3. for D1-D6: thickness elasticities, then blind thickness recovery from the
     SCAPS and from the wxAMPS figures of merit (300-1300 nm, 41-point table)
No parameter is adjusted to improve agreement.

Usage (from the repository root):
    python scripts/run_published_check.py            # full, ~10 min
    python scripts/run_published_check.py --quick    # steps 1-2 only, ~20 s
"""
import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from physics import published_validation as pv   # noqa: E402

OUT = ROOT / "artifacts" / "published_check_hossain2022.json"


def main(quick: bool = False, out: Path = OUT) -> dict:
    data = pv.load_published()
    res = {"generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "source": data["reference"], "criteria": pv.CRITERIA,
           "tuned_parameters": [], "notes": data["notes"],
           "how_to_regenerate": "python scripts/run_published_check.py"}
    t0 = time.time()
    res["contact_check"] = pv.contact_reduction_check("D2", data)
    print("contact check max rel diff", res["contact_check"]["max_rel_diff"], flush=True)
    res["compare"] = []
    for dev in pv.published_devices(data):
        r = pv.compare_device(dev, data)
        res["compare"].append(r)
        print(dev, {k: round(r[k], 3) for k in ("Jsc", "Voc", "FF", "PCE")},
              {c: r[c]["pass"] for c in ("scaps", "wxamps") if c in r}, flush=True)
    if not quick:
        res["recover"] = []
        grid = pv.thickness_grid(41)
        for dev in ("D1", "D2", "D3", "D4", "D5", "D6"):
            spec = pv.published_stack(dev, data)
            row = {"device": dev, **pv.thickness_elasticity(spec)}
            table = pv.tabulate_thickness(spec, grid)
            row["n_valid_grid"] = table["n_valid"]
            row["table"] = {"grid_nm": grid.tolist(), "Jsc": table["table"][:, 0].tolist(),
                            "Voc": table["table"][:, 1].tolist(), "FF": table["table"][:, 2].tolist()}
            for code in ("scaps", "wxamps"):
                p = pv.published_values(dev, code, data)
                rec = pv.recover_thickness(table, [p["Jsc"], p["Voc"], p["FF"] / 100])
                rec.pop("loss_curve")
                rec["error_pct"] = (rec["recovered_d_nm"] - spec.d_abs) / spec.d_abs * 100
                row[code] = rec
            res["recover"].append(row)
            print(dev, round(row["score_d"], 4), {c: (round(row[c]["recovered_d_nm"], 1), row[c]["at_window_edge"])
                                                 for c in ("scaps", "wxamps")}, flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out, "w"), indent=1, default=float)
    print("wrote", out)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    main(a.quick, Path(a.out))
