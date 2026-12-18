"""Single entry point that regenerates every analysis output in a declared order.

Usage (from the repository root, after ``python -m pip install -r requirements-lock.txt``):

    python run_all.py                         # full run into ./reproduced/<UTC timestamp>
    python run_all.py --output-root my_run    # choose the output directory
    python run_all.py --steps transfer records  # run selected steps only

Outputs are written under ``--output-root`` (exported to the scripts as
``PFAS_OUTPUT_ROOT``), so curated files committed in ``03_Figures``/``04_Tables``
are never overwritten unless ``--output-root .`` is given explicitly.  The final
step writes ``reproducibility_manifest.csv`` (file, generating script, SHA-256) and
``verification_against_committed.csv`` (regenerated versus committed tables).
Inputs are read only from ``05_Source_Data``; no network access is required.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent

STEPS = [
    ("figures", "07_Scripts/generate_pfas_paper_figures.py",
     "Figs 1, 3, 4, 6, 7 and S9; split, censoring, interval, SHAP and temporal tables"),
    ("baselines", "07_Scripts/run_baselines_retransformation_temporal_controls.py",
     "Prediction-time baselines, prediction summaries, temporal controls, ridge/OLS sensitivity"),
    ("supplementary", "07_Scripts/build_supplementary_evidence.py",
     "Evidence flow, study inventory, predictor and fold tables; Figs S1-S4"),
    ("fixed_holdout", "07_Scripts/run_fixed_study_holdout.py",
     "Fixed 13-study holdout with row-random configuration selection (Fig. 2 numbers)"),
    ("fixed_holdout_figure", "07_Scripts/draw_fixed_study_holdout.py", "Fig. 2"),
    ("partitions", "07_Scripts/run_partitions_threshold_bootstrap_intervals.py",
     "Grouped selection, 2x2 comparison, 50 partitions, threshold, paired bootstrap, Webb intervals, study-unit intervals"),
    ("ranking", "07_Scripts/compute_design_spread_and_within_study_ranking.py",
     "Table 1 SD/nRMSE, within-study concordance with paired bootstrap, interval inputs; reads earlier tables, writes new files only"),
    ("author_rule", "07_Scripts/run_author_rule_sensitivity.py", "Author-rule A2353 sensitivity (Table S16)"),
    ("designs", "07_Scripts/run_designs_tuning_diagnostics.py",
     "Dataset registry, fold tables, overlap, harmonised and nested designs, expanded baselines, AFT and applicability diagnostics"),
    ("diagnostic_figures", "07_Scripts/draw_diagnostic_figures.py", "Figs S5-S7 from saved tables"),
    ("transfer", "07_Scripts/run_transfer_sensitivity_analyses.py",
     "Conditional-mean comparisons, paired ranking, study-specific limits, local calibration, boosting length, extended grid, preprints, descriptors"),
    ("transfer_figures", "07_Scripts/draw_transfer_sensitivity_figures.py", "Figs 5 and S8 from saved tables"),
    ("records", "07_Scripts/build_reproducibility_records.py",
     "Data dictionary, environment lock, provenance table, SHA-256 manifest and verification"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--steps", nargs="*", choices=[s[0] for s in STEPS])
    parser.add_argument("--jobs", type=int, default=8, help="parallel workers for nested tuning")
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(args.output_root) if args.output_root else ROOT / "reproduced" / stamp
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PFAS_OUTPUT_ROOT": str(out), "PFAS_N_JOBS": str(args.jobs), "MPLBACKEND": "Agg",
           "PYTHONIOENCODING": "utf-8"}
    selected = [s for s in STEPS if not args.steps or s[0] in args.steps]
    log = []
    for key, script, purpose in selected:
        t0 = time.time()
        print(f"\n=== [{key}] {script}", flush=True)
        cmd = [sys.executable, script]
        if key == "records":
            cmd += ["--compare-to", str(ROOT)]
        proc = subprocess.run(cmd, cwd=ROOT, env=env)
        log.append({"step": key, "script": script, "purpose": purpose, "return_code": proc.returncode,
                    "runtime_seconds": round(time.time() - t0, 1)})
        (out / "run_all_log.json").write_text(json.dumps({"output_root": str(out), "python": sys.version, "steps": log}, indent=2),
                                              encoding="utf-8")
        if proc.returncode != 0:
            sys.exit(f"step {key} failed with return code {proc.returncode}")
    print(f"\nAll requested steps completed; outputs in {out}")


if __name__ == "__main__":
    main()
