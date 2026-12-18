"""Draw Fig. 5 and Fig. S8 from saved tables (no model fitting).

Fig. 5   applicability distance (a, b) and study-offset calibration with local measurements (c).
Fig. S8  within-study associations: exposure support, binary-exposure overlap, unpenalised OLS estimates
         with Webb intervals, approximate E-values and sensitivity checks.
Inputs: 04_Tables/applicability_distance_error_exact_rows.csv, 04_Tables/causal_support_audit.csv,
04_Tables/monovalent_overlap_*.csv and 04_Tables/TransferSensitivity/*.csv.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = Path(os.environ.get("PFAS_OUTPUT_ROOT", ROOT))
TABLES = OUTPUT_ROOT / "04_Tables"
TS = TABLES / "TransferSensitivity"
FIGS = OUTPUT_ROOT / "03_Figures"
sys.path.insert(0, str(ROOT / "07_Scripts"))
import generate_pfas_paper_figures as core  # noqa: E402

BLUE, CORAL, GREEN, TEAL, LAVENDER, GOLD, GRAY = core.BLUE, core.CORAL, core.GREEN, core.TEAL, core.LAVENDER, core.GOLD, core.GRAY
INK, MUTED = core.INK, core.MUTED
EXPOSURE = {"Monovalent cations": ("Monovalent", CORAL), "Divalent cations": ("Divalent", BLUE), "DOC": ("DOC", GOLD)}


def fig5() -> None:
    d = pd.read_csv(TABLES / "applicability_distance_error_exact_rows.csv")
    loc = pd.read_csv(TS / "local_calibration_summary.csv")

    def f_a(ax):
        ax.scatter(d["relative_distance"], d["absolute_error_pp"], s=17, facecolors="none", edgecolors=TEAL, alpha=0.35, linewidth=0.65)
        b = d.groupby(pd.qcut(d["relative_distance"], 6, duplicates="drop"), observed=True).mean(numeric_only=True)
        ax.plot(b["relative_distance"], b["absolute_error_pp"], "o-", color=CORAL, markeredgecolor=INK, linewidth=2.2)
        core.clean_axis(ax, "Relative kNN distance to training rows", "Absolute error (pp)")
        ax.set_xscale("symlog", linthresh=0.25, linscale=1.0, base=10)
        ax.set_xticks([0, 1, 5, 30], ["0", "1", "5", "30"])
        ax.minorticks_off()
        core.numeric_ticks(ax, x=False, n=5)

    def f_b(ax):
        e = d.sort_values("relative_distance", kind="stable")["absolute_error_pp"].to_numpy()
        cov = np.linspace(0.35, 1, 14)
        rmse = [np.sqrt(np.mean(e[: max(5, int(len(e) * q))] ** 2)) for q in cov]
        ax.plot(100 * cov, rmse, "o-", color=core.PLOT_COLORS["navy"], markerfacecolor=BLUE, markeredgecolor=INK, linewidth=2.2)
        core.clean_axis(ax, "Predictions retained (%)", "RMSE of retained rows (pp)")
        core.numeric_ticks(ax, n=5)

    def f_c(ax):
        for method, lab, col, mk in [("AFT P50 + study offset", "AFT P50 + raw offset", GRAY, "^"),
                                     ("AFT P50 + shrunken study offset", "AFT P50 + shrunken offset", CORAL, "o"),
                                     ("AFT mean + shrunken study offset", "AFT mean + shrunken offset", BLUE, "s"),
                                     ("Training mean + shrunken local mean", "Local mean only, shrunken", GREEN, "D")]:
            t = loc.loc[loc["method"] == method].sort_values("k")
            ax.plot(t["k"], t["rmse_pp"], marker=mk, color=col, markeredgecolor=INK, markeredgewidth=0.7, linewidth=2.0, markersize=7, label=lab)
        core.clean_axis(ax, "Local exact measurements, k", "RMSE on remaining rows (pp)")
        ax.set_xticks(range(6))
        ax.set_ylim(8.4, 13.6)
        ax.legend(loc="upper right", fontsize=11.2, frameon=False, borderaxespad=0.2, handlelength=1.8, labelspacing=0.35)

    panels = [f_a, f_b, f_c]
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.4))
    for f, ax in zip(panels, axes):
        f(ax)
    fig.subplots_adjust(wspace=0.36)
    core.save_publication_figure(fig, FIGS / "Fig05_Applicability_and_local_calibration", "Fig05_Applicability_and_local_calibration", panels,
                                 [(6.3, 5)] * 3, source_script=Path(__file__), combined_axes=axes)


def fig_s8() -> None:
    support = pd.read_csv(TABLES / "causal_support_audit.csv").set_index("treatment")
    ov = pd.read_csv(TABLES / "monovalent_overlap_diagnostic.csv")
    ovs = pd.read_csv(TABLES / "monovalent_overlap_summary.csv").iloc[0]
    est = pd.read_csv(TS / "within_study_ols_estimates.csv")
    chk = pd.read_csv(TS / "within_study_ols_checks.csv").set_index("check")
    names = [EXPOSURE[e][0] for e in est["exposure"]]
    cols = [EXPOSURE[e][1] for e in est["exposure"]]

    def f_a(ax):
        order = ["Trivalent", "DOC", "Divalent", "Monovalent"]
        col = dict(zip(names, cols)) | {"Trivalent": GRAY}
        for i, k in enumerate(order):
            r, v = float(support.loc[k, "reporting_studies"]), float(support.loc[k, "within_study_varying_studies"])
            ax.hlines(i, v, r, color="#CBD2D9", linewidth=3, zorder=1)
            ax.scatter(r, i, s=76, facecolor="white", edgecolor=col[k], linewidth=2, zorder=3)
            ax.scatter(v, i, s=76, facecolor=col[k], edgecolor=INK, linewidth=0.7, zorder=4)
            ax.text(r + 2.0, i, f"{int(v)}/{int(r)}", va="center", fontsize=12, color=INK)
        ax.scatter([], [], s=64, facecolor=MUTED, edgecolor=INK, linewidth=0.7, label="Varying within study")
        ax.scatter([], [], s=64, facecolor="white", edgecolor=MUTED, linewidth=2, label="Reporting")
        ax.set_yticks(range(4), order)
        core.clean_axis(ax, "Number of studies", None)
        ax.set_xlim(0, 44)
        core.numeric_ticks(ax, y=False, n=5)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=11, frameon=False, borderaxespad=0, columnspacing=1.0, handletextpad=0.2)

    def f_b(ax):
        for exposed, color, lab in [(False, BLUE, "Zero"), (True, CORAL, "Non-zero")]:
            sns.kdeplot(ov.loc[ov["exposed"].eq(exposed), "propensity"], ax=ax, color=color, fill=True, alpha=0.22, linewidth=2, label=lab, warn_singular=False)
        for v in (ovs.common_support_low, ovs.common_support_high):
            ax.axvline(v, color=MUTED, linestyle="--", linewidth=1)
        core.clean_axis(ax, "Propensity of non-zero\nmonovalent cations", "Density")
        ax.set_xlim(0, 1)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=11.5, frameon=False, borderaxespad=0)
        core.numeric_ticks(ax, n=5)

    def f_c(ax):
        for i, r in est.iterrows():
            ax.errorbar(r.effect_pp, i, xerr=[[r.effect_pp - r.webb_low_pp], [r.webb_high_pp - r.effect_pp]], fmt="o", markersize=7, color=cols[i],
                        markerfacecolor="white", markeredgecolor=INK, capsize=5, linewidth=2)
        ax.axvline(0, color=MUTED, linestyle="--", linewidth=1.2)
        ax.set_yticks(range(3), names)
        ax.set_ylim(-0.5, 2.5)
        core.clean_axis(ax, "OLS association\n(pp per within-study SD)", None)
        core.numeric_ticks(ax, y=False, n=5)

    def f_d(ax):
        v = est["e_value"].to_numpy(float)
        ax.barh(range(3), v - 1, left=1, color=cols, edgecolor=INK, linewidth=0.8)
        ax.scatter(est["e_value_interval_limit"], range(3), marker="D", s=45, facecolor="white", edgecolor=INK, zorder=4, label="Interval limit")
        for i, q in enumerate(v):
            ax.text(q + 0.006, i, f"{q:.2f}", va="center", fontsize=12)
        ax.set_yticks(range(3), names)
        core.clean_axis(ax, "Approximate E-value", None)
        ax.set_xlim(0.98, v.max() + 0.06)
        core.numeric_ticks(ax, y=False, n=4)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=11.5, frameon=False, borderaxespad=0)

    def f_e(ax):
        order = ["Primary OLS", "Placebo exposure", "Random covariate", "80% of studies"]
        for i, (k, col) in enumerate(zip(order, [CORAL, GOLD, GREEN, BLUE])):
            r = chk.loc[k]
            ax.errorbar(r.estimate, i, xerr=[[r.estimate - r.low], [r.high - r.estimate]], fmt="o", color=col, markerfacecolor="white", markeredgecolor=INK, capsize=5, linewidth=2)
        ax.axvline(0, color=MUTED, linestyle="--", linewidth=1.2)
        ax.axvline(chk.loc["Primary OLS", "estimate"], color=CORAL, linestyle=":", linewidth=1.4)
        ax.set_yticks(range(4), order)
        core.clean_axis(ax, "Monovalent-cation coefficient (logit scale)", None)
        core.numeric_ticks(ax, y=False, n=5)

    panels = [f_a, f_b, f_c, f_d, f_e]
    fig = plt.figure(figsize=(14.4, 8.2))
    top = fig.add_gridspec(2, 3, hspace=0.55, wspace=0.50)
    axes = [fig.add_subplot(top[0, 0]), fig.add_subplot(top[0, 1]), fig.add_subplot(top[0, 2]), fig.add_subplot(top[1, 0]), fig.add_subplot(top[1, 1:])]
    for f, ax in zip(panels, axes):
        f(ax)
    core.save_publication_figure(fig, FIGS / "Supplementary" / "FigS08_Within_Study_Associations", "FigS08_within_study_associations", panels,
                                 [(7, 5.5)] * 5, source_script=Path(__file__), combined_axes=axes)


if __name__ == "__main__":
    fig5()
    fig_s8()
    print("Fig. 5 and Fig. S8 drawn")
