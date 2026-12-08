"""Generate all five WRM print-native 600-DPI editorial figures for EvoOpt-Surrogate-Bench."""

from __future__ import annotations

import json
from pathlib import Path
import platform
import sys

if sys.platform == "win32" and hasattr(platform, "_wmi"):
    platform._wmi = None

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import evoopt as eo
from evoopt.editorial_style import (
    C_BLUE,
    C_BRONZE,
    C_BURGUNDY,
    C_CHARCOAL,
    C_PLUM,
    C_SLATE,
    C_TEAL,
    HERO_WASH,
    INK,
    MM,
    REF_LINE,
    ROW_STRIPE,
    SEP_LINE,
    add_panel_header,
    apply_editorial_rc,
    get_wine_cmap,
    save_editorial_png,
    style_panel_horizontal,
    style_panel_tinted,
)

ASSETS = ROOT / "assets"
RESULTS = ROOT / "results"


def _fmt_p_short(p: float) -> str:
    if p < 1e-3:
        return f"p={p:.1e}"
    return f"p={p:.2f}"


def make_fig1_truss_and_matched_so(mc: dict) -> None:
    apply_editorial_rc()
    fig = plt.figure(figsize=(194 * MM, 92 * MM), dpi=600)
    gs = fig.add_gridspec(1, 2, left=0.075, right=0.985, bottom=0.140, top=0.875, wspace=0.31, width_ratios=[1.02, 1.15])

    # Panel (a): Three-bar truss constrained landscape & 160-eval sample points
    ax0 = fig.add_subplot(gs[0, 0])
    style_panel_tinted(ax0, grid_axis="both")
    prob = eo.get_problem("three_bar_truss")
    g1 = np.linspace(0.35, 1.00, 220)
    g2 = np.linspace(0.05, 1.00, 220)
    X1, X2 = np.meshgrid(g1, g2)
    pts = np.column_stack([X1.ravel(), X2.ravel()])
    f_val, G_val = prob.evaluate(pts)
    feas = np.all(G_val <= 0.0, axis=1).reshape(X1.shape)
    F_grid = np.where(feas, f_val.reshape(X1.shape), np.nan)

    ax0.contourf(X1, X2, (~feas).astype(float), levels=[0.5, 1.5], colors=["#E9EEF2"], alpha=0.85, zorder=1)
    ax0.contourf(X1, X2, F_grid, levels=12, cmap=get_wine_cmap(), alpha=0.82, zorder=2)
    ax0.contour(X1, X2, np.max(G_val, axis=1).reshape(X1.shape), levels=[0.0], colors=[C_CHARCOAL], linewidths=1.35, linestyles="--", zorder=4)

    tr_de = np.asarray(mc["so_sample_trajectories_seed1000_truss"]["DE_160"])
    tr_sa = np.asarray(mc["so_sample_trajectories_seed1000_truss"]["SA-HEOA"])
    de_pop = mc["so_matched_160_summary"]["three_bar_truss"]["DE_160"]["pop_size"]
    ax0.scatter(tr_de[:, 0], tr_de[:, 1], s=13, color=C_BLUE, alpha=0.55, edgecolors="none", label=f"DE (160, pop={de_pop})", zorder=5)
    ax0.scatter(tr_sa[:, 0], tr_sa[:, 1], s=16, color=C_TEAL, alpha=0.80, edgecolors="white", linewidths=0.3, label="SA-HEOA (160)", zorder=6)
    ax0.scatter([prob.x_opt[0]], [prob.x_opt[1]], s=65, marker="*", color=C_BURGUNDY, edgecolors=INK, linewidths=0.5, label="Exact optimum", zorder=7)

    ax0.text(0.46, 0.20, "Infeasible\n($g_1 > 0$)", fontsize=9.2, color=REF_LINE, ha="center", va="center", zorder=7)
    ax0.set_xlim(0.35, 1.00)
    ax0.set_ylim(0.05, 1.00)
    ax0.set_xlabel("Cross-section $x_1$")
    ax0.set_ylabel("Cross-section $x_2$")
    ax0.legend(loc="upper right", frameon=False, fontsize=9.0, handletextpad=0.35, borderaxespad=0.2)
    add_panel_header(ax0, "a", "Three-bar truss search (160 evals)", x_title=0.11, y=1.04)

    # Panel (b): Matched 160-evaluation median relative gap (%) across the 3 structural problems
    ax1 = fig.add_subplot(gs[0, 1])
    style_panel_horizontal(ax1)
    probs = [
        ("pressure_vessel", "Pressure\nvessel"),
        ("tension_compression_spring", "Spring\ndesign"),
        ("three_bar_truss", "Three-bar\ntruss"),
    ]

    def _wall_range(ak: str) -> str:
        ws = [mc["so_matched_160_summary"][pk][ak]["mean_wall_sec"] for pk, _ in probs]
        lo_w, hi_w = min(ws), max(ws)
        if hi_w >= 0.5:
            return f"{lo_w:.1f}-{hi_w:.1f} s"
        return f"{lo_w:.3f}-{hi_w:.3f} s"

    algs = [
        ("SA-HEOA", f"SA-HEOA (GP, {_wall_range('SA-HEOA')})", C_BURGUNDY, "o"),
        ("SA-HEOA-DEns", f"SA-HEOA-DEns ({_wall_range('SA-HEOA-DEns')})", C_PLUM, "v"),
        ("HEOA_160", f"HEOA (tuned, {_wall_range('HEOA_160')})", C_BRONZE, "s"),
        ("DE_160", f"DE (tuned, {_wall_range('DE_160')})", C_TEAL, "^"),
        ("PSO_160", f"PSO (tuned, {_wall_range('PSO_160')})", C_BLUE, "D"),
    ]
    y_centers = np.arange(len(probs)) * 1.45
    offsets = [0.36, 0.18, 0.0, -0.18, -0.36]
    for yi, (pk, _) in enumerate(probs):
        yc = y_centers[yi]
        if yi % 2 == 0:
            ax1.axhspan(yc - 0.56, yc + 0.56, color=ROW_STRIPE, zorder=0)
        for off, (ak, lbl, col, mk) in zip(offsets, algs):
            rec = mc["so_matched_160_summary"][pk][ak]
            vals = np.array([v for v in rec["per_seed_rel_gap_pct"] if v is not None], dtype=float)
            if len(vals) == 0:
                continue
            vals_clip = np.maximum(vals, 1e-4)
            q25, med, q75 = np.percentile(vals_clip, [25, 50, 75])
            ax1.plot([q25, q75], [yc + off, yc + off], color=col, lw=1.6, zorder=3)
            ax1.scatter([med], [yc + off], color=col, marker=mk, s=28, zorder=4, label=lbl if yi == 0 else None)

    ax1.set_xscale("log")
    ax1.set_xlim(8e-5, 8e2)
    ax1.set_xticks([1e-4, 1e-2, 1e0, 1e2])
    ax1.set_yticks(y_centers)
    ax1.set_yticklabels([p[1] for p in probs])
    ax1.set_ylim(-0.68, y_centers[-1] + 2.35)
    ax1.set_xlabel("Median relative gap to $f^*$ at 160 evals (%, IQR)")
    ax1.legend(loc="upper left", bbox_to_anchor=(0.01, 1.00), frameon=False, fontsize=9.0, handletextpad=0.35, labelspacing=0.18)
    add_panel_header(ax1, "b", "Matched 160-eval gap and wall-clock cost", x_title=0.10, y=1.04)

    save_editorial_png(fig, ASSETS / "three_bar_truss_landscape_and_trajectory.png")


def make_fig2_convergence(mc: dict) -> None:
    apply_editorial_rc()
    npz = np.load(RESULTS / "benchmark_trajectories.npz")
    fig = plt.figure(figsize=(194 * MM, 82 * MM), dpi=600)
    gs = fig.add_gridspec(1, 3, left=0.068, right=0.988, bottom=0.165, top=0.79, wspace=0.25)

    specs = [
        ("three_bar_truss", "a", "Three-bar truss ($D=2$)"),
        ("tension_compression_spring", "b", "Spring ($D=3$)"),
        ("pressure_vessel", "c", "Pressure vessel ($D=4$)"),
    ]
    series = [
        ("SA_HEOA", "SA-HEOA (160)", C_BURGUNDY, "-", 1.9),
        ("SA_HEOA_DEns", "SA-HEOA-DEns (160)", C_PLUM, "-.", 1.5),
        ("HEOA", "HEOA (1,500)", C_BRONZE, "-", 1.5),
        ("DE", "DE (1,500)", C_TEAL, "--", 1.5),
        ("PSO", "PSO (1,500)", C_SLATE, ":", 1.5),
    ]

    handles_top, labels_top = [], []
    for idx, (pk, tag, title) in enumerate(specs):
        ax = fig.add_subplot(gs[0, idx])
        style_panel_tinted(ax, grid_axis="both")
        prob = eo.get_problem(pk)
        f_opt = float(prob.f_opt)

        for alg_key, lbl, col, ls, lw in series:
            grid = npz[f"{pk}__{alg_key}__grid"]
            curves = npz[f"{pk}__{alg_key}__curves"]
            rel = 100.0 * np.abs(curves - f_opt) / max(abs(f_opt), 1e-12)
            rel = np.where(np.isfinite(rel), np.maximum(rel, 1e-4), np.nan)
            med = np.nanmedian(rel, axis=0)
            q25 = np.nanpercentile(rel, 25, axis=0)
            q75 = np.nanpercentile(rel, 75, axis=0)
            (ln,) = ax.plot(grid, med, color=col, linestyle=ls, linewidth=lw, zorder=4)
            if alg_key in ("SA_HEOA", "HEOA"):
                ax.fill_between(grid, q25, q75, color=col, alpha=0.14, linewidth=0, zorder=2)
            if idx == 0:
                handles_top.append(ln)
                labels_top.append(lbl)

        # Plot matched tuned DE (160 evals) control marker at N=160
        de160_med = max(mc["so_matched_160_summary"][pk]["DE_160"]["median_rel_gap_pct"], 1e-4)
        sc = ax.scatter([160], [de160_med], color=C_BLUE, marker="^", s=38, edgecolors=INK, linewidths=0.5, zorder=6)
        if idx == 0:
            handles_top.append(sc)
            labels_top.append("DE (160, tuned)")

        ax.set_yscale("log")
        ax.set_xlim(0, 1540)
        ax.set_xticks([160, 750, 1500])
        ax.set_xlabel("Simulator evaluations")
        if idx == 0:
            ax.set_ylabel("Median relative gap (%)")
        add_panel_header(ax, tag, title, x_title=0.13, y=1.04)

    fig.legend(
        handles_top, labels_top, loc="upper center", bbox_to_anchor=(0.52, 0.985),
        ncol=3, frameon=False, fontsize=9.1, columnspacing=1.2, handletextpad=0.4,
    )
    save_editorial_png(fig, ASSETS / "surrogate_efficiency_convergence.png")


def make_fig3_pareto_and_moo_ablation(mc: dict) -> None:
    apply_editorial_rc()
    sb = json.loads((RESULTS / "small_budget_tuning.json").read_text(encoding="utf-8"))
    bench = json.loads((RESULTS / "engineering_opt_benchmark.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(194 * MM, 90 * MM), dpi=600)
    gs = fig.add_gridspec(1, 2, left=0.072, right=0.988, bottom=0.145, top=0.865, wspace=0.56, width_ratios=[0.96, 1.14])

    # Panel (a): Simulated AOP Pareto front (seed 1000 held-out 220 evals + reference front)
    ax0 = fig.add_subplot(gs[0, 0])
    style_panel_tinted(ax0, grid_axis="both")
    prob_aop = eo.AOPOzonationKineticsMOO()
    pf_ref = prob_aop.pareto_front(n_points=1000)
    order = np.argsort(pf_ref[:, 0])
    ax0.plot(pf_ref[order, 0], pf_ref[order, 1], color=C_CHARCOAL, lw=1.6, ls="--", label="Reference front", zorder=3)

    aop_nsga_mean = sb["summaries"]["aop_ozonation"]["NSGA-II tuned"]["mean_hv_ratio_pct"]
    aop_moead_mean = sb["summaries"]["aop_ozonation"]["MOEA/D tuned"]["mean_hv_ratio_pct"]
    if aop_nsga_mean >= aop_moead_mean:
        aop_best_alg, aop_best_var, aop_best_lbl, aop_best_mean = (
            "NSGA-II", "Tuned_NSGA2", "Tuned NSGA-II", aop_nsga_mean
        )
    else:
        aop_best_alg, aop_best_var, aop_best_lbl, aop_best_mean = (
            "MOEA/D", "Tuned_MOEAD", "Tuned MOEA/D", aop_moead_mean
        )
    aop_sa_mean = sb["summaries"]["aop_ozonation"]["SA-NSGA-II fixed"]["mean_hv_ratio_pct"]
    for alg, col, mk, lab in [
        (aop_best_alg, C_BRONZE, "s", f"{aop_best_lbl} ({aop_best_mean:.1f}%)"),
        ("SA-NSGA-II", C_BURGUNDY, "o", f"SA-NSGA-II ({aop_sa_mean:.1f}%)"),
    ]:
        row = next(
            r for r in sb["test_runs"]
            if r["problem"] == "aop_ozonation" and r["algorithm"] == alg and r["seed"] == 1000
            and (alg == "SA-NSGA-II" or r["parameters"] == sb["selections"]["aop_ozonation"][alg]["parameters"])
        )
        pts = np.asarray(row["front_f"])
        ax0.scatter(pts[:, 0], pts[:, 1], s=22, color=col, marker=mk, alpha=0.88, edgecolors="white", linewidths=0.3, label=lab, zorder=5)

    knee = bench["aop_ozonation_knee_point"]
    f_knee = [1.0 - knee["micropollutant_removal_pct"] / 100.0, knee["EEO_kWh_m3_order"]]
    ax0.scatter(
        [f_knee[0]], [f_knee[1]], s=58, marker="*", color=C_TEAL, edgecolors=INK, linewidths=0.5, zorder=6,
        label="Knee (SA-NSGA-II, 220)",
    )

    ax0.set_xlabel(r"Residual fraction $1 - \eta = C_t / C_0$")
    ax0.set_ylabel(r"Energy $\mathrm{EE/O}$ ($\mathrm{kWh\,m^{-3}\,order^{-1}}$)")
    ax0.legend(loc="upper right", frameon=False, fontsize=9.0, handletextpad=0.32, labelspacing=0.24)
    add_panel_header(ax0, "a", "Simulated AOP front", x_title=0.12, y=1.04)

    # Panel (b): 220-eval MOO component decomposition (WRM Fig. 4 style)
    ax1 = fig.add_subplot(gs[0, 1])
    style_panel_horizontal(ax1)
    p_lookup = {
        (c["prob_key"], c["contrast"]): c["p_holm"]
        for c in mc["moo_220_component_contrasts"]
    }
    p_aop_nobg = p_lookup[("aop_ozonation", "SA_full minus SA_no_beta_g (HV %)")]
    p_rz_gpmean = p_lookup[("shifted_rotated_zdt1", "SA_full minus SA_gp_mean (HV %)")]

    rows_spec = [
        ("aop_ozonation", "SA_full", "AOP: Full SA-NSGA-II", C_BURGUNDY, HERO_WASH),
        ("aop_ozonation", "SA_no_beta_g", f"AOP: No $\\beta_g$ ({_fmt_p_short(p_aop_nobg)})", C_TEAL, None),
        ("aop_ozonation", "SA_gp_mean", "AOP: GP mean ($\\kappa=0$)", C_BRONZE, ROW_STRIPE),
        ("aop_ozonation", aop_best_var, f"AOP: {aop_best_lbl}", C_BLUE, None),
        ("shifted_rotated_zdt1", "SA_full", "Rot-ZDT1: Full SA", C_BURGUNDY, HERO_WASH),
        ("shifted_rotated_zdt1", "SA_gp_mean", f"Rot-ZDT1: GP mean ({_fmt_p_short(p_rz_gpmean)})", C_BRONZE, None),
        ("shifted_rotated_zdt1", "Tuned_NSGA2", "Rot-ZDT1: Tuned NSGA-II", C_BLUE, ROW_STRIPE),
    ]
    n_r = len(rows_spec)
    y_pos = np.arange(n_r)[::-1]
    min_lo_seen = 100.0
    for yi, (pk, vk, label, col, wash) in zip(y_pos, rows_spec):
        if wash is not None:
            ax1.axhspan(yi - 0.44, yi + 0.44, color=wash, zorder=0)
        rec = mc["moo_220_component_ablation"][pk][vk]
        vals = np.asarray(rec["per_seed_hv_ratio_pct"], dtype=float)
        mean_v = float(vals.mean())
        lo_v, hi_v = np.percentile(vals, [10, 90])
        min_lo_seen = min(min_lo_seen, float(lo_v))
        ax1.plot([lo_v, hi_v], [yi, yi], color=col, lw=1.8, zorder=3)
        ax1.scatter([mean_v], [yi], color=col, s=34, zorder=4)
        ax1.text(min(hi_v + 1.4, 102.5), yi, f"{mean_v:.1f}%", va="center", ha="left", fontsize=9.1, color=INK)

    ax1.axhline(2.5, color=SEP_LINE, lw=0.8, ls="--", zorder=2)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([r[2] for r in rows_spec])
    x_left = min(22.0, float(np.floor((min_lo_seen - 4.0) / 2.0) * 2.0))
    ax1.set_xlim(x_left, 114.0)
    ax1.set_ylim(-0.6, n_r - 0.4)
    ax1.set_xlabel("Mean HV / reference HV at 220 evals (%)")
    add_panel_header(ax1, "b", "Component ablation (20 held-out seeds)", x_title=0.10, y=1.04)

    save_editorial_png(fig, ASSETS / "pareto_frontier_chemical_and_zdt.png")


def make_fig4_constraint_handlers(mc: dict) -> None:
    apply_editorial_rc()
    fig = plt.figure(figsize=(194 * MM, 98 * MM), dpi=600)
    gs = fig.add_gridspec(1, 2, left=0.082, right=0.988, bottom=0.135, top=0.875, wspace=0.48, width_ratios=[0.96, 1.12])

    # Panel (a): Handler relative gap across 3 problems (1,500 evals, 20 seeds)
    ax0 = fig.add_subplot(gs[0, 0])
    style_panel_horizontal(ax0)
    probs = [
        ("pressure_vessel", "Pressure\nvessel"),
        ("tension_compression_spring", "Spring\ndesign"),
        ("three_bar_truss", "Three-bar\ntruss"),
    ]
    handlers = [
        ("deb", "Deb feasibility", C_BURGUNDY, "o"),
        ("epsilon", "$\\epsilon$-constraint", C_TEAL, "s"),
        ("penalty", "Adaptive penalty", C_BRONZE, "^"),
    ]
    yc_arr = np.arange(len(probs)) * 1.25
    offs = [0.24, 0.0, -0.24]
    for yi, (pk, _) in enumerate(probs):
        yc = yc_arr[yi]
        if yi % 2 == 0:
            ax0.axhspan(yc - 0.46, yc + 0.46, color=ROW_STRIPE, zorder=0)
        for off, (hk, lbl, col, mk) in zip(offs, handlers):
            raw_gaps = [v for v in mc["handler_1500_summary"][pk][hk]["per_seed_rel_gap_pct"] if v is not None]
            if not raw_gaps:
                continue
            gaps = np.maximum(np.asarray(raw_gaps, dtype=float), 1e-4)
            q25, med, q75 = np.percentile(gaps, [25, 50, 75])
            ax0.plot([q25, q75], [yc + off, yc + off], color=col, lw=1.8, zorder=3)
            ax0.scatter([med], [yc + off], color=col, marker=mk, s=30, zorder=4, label=lbl if yi == 0 else None)

    ax0.set_xscale("log")
    ax0.set_xlim(2e-4, 40.0)
    ax0.set_xticks([1e-3, 1e-1, 1e1])
    ax0.set_yticks(yc_arr)
    ax0.set_yticklabels([p[1] for p in probs])
    ax0.set_ylim(-0.58, yc_arr[-1] + 1.55)
    ax0.set_xlabel("Median relative gap at 1,500 evals (%, IQR)")
    ax0.legend(loc="upper left", bbox_to_anchor=(0.01, 1.00), frameon=False, fontsize=9.0, handletextpad=0.35, labelspacing=0.20)
    add_panel_header(ax0, "a", "Constraint handlers in HEOA", x_title=0.11, y=1.04)

    # Panel (b): ALL 9 pairwise contrasts (including epsilon - penalty)
    ax1 = fig.add_subplot(gs[0, 1])
    style_panel_horizontal(ax1)
    pairs = list(mc["handler_1500_contrasts"])
    short_names = {
        ("three_bar_truss", "epsilon minus deb"): "Truss: $\\epsilon$ - Deb",
        ("three_bar_truss", "penalty minus deb"): "Truss: Pen. - Deb",
        ("three_bar_truss", "epsilon minus penalty"): "Truss: $\\epsilon$ - Pen.",
        ("tension_compression_spring", "epsilon minus deb"): "Spring: $\\epsilon$ - Deb",
        ("tension_compression_spring", "penalty minus deb"): "Spring: Pen. - Deb",
        ("tension_compression_spring", "epsilon minus penalty"): "Spring: $\\epsilon$ - Pen.",
        ("pressure_vessel", "epsilon minus deb"): "Vessel: $\\epsilon$ - Deb",
        ("pressure_vessel", "penalty minus deb"): "Vessel: Pen. - Deb",
        ("pressure_vessel", "epsilon minus penalty"): "Vessel: $\\epsilon$ - Pen.",
    }
    yp = np.arange(len(pairs))[::-1]
    all_lo = [c["ci95_rel_gap_pct"][0] for c in pairs if c["ci95_rel_gap_pct"] is not None]
    all_hi = [c["ci95_rel_gap_pct"][1] for c in pairs if c["ci95_rel_gap_pct"] is not None]
    x_min = min(-8.0, float(np.floor(min(all_lo) - 1.5))) if all_lo else -10.0
    x_ci_max = max(6.0, float(np.ceil(max(all_hi) + 1.0))) if all_hi else 6.0
    x_span = x_ci_max - x_min
    x_txt = x_ci_max + 0.04 * x_span
    x_max = x_txt + 0.36 * x_span

    ax1.axvline(0.0, color=REF_LINE, lw=1.0, ls="--", zorder=2)
    for yi, c in zip(yp, pairs):
        if yi % 2 == 1:
            ax1.axhspan(yi - 0.42, yi + 0.42, color=ROW_STRIPE, zorder=0)
        if c["ci95_rel_gap_pct"] is not None:
            md = c["mean_diff_rel_gap_pct"]
            lo, hi = c["ci95_rel_gap_pct"]
            if c["contrast"] == "epsilon minus penalty":
                col = C_PLUM
            elif "epsilon" in c["contrast"]:
                col = C_TEAL
            else:
                col = C_BRONZE
            ax1.plot([lo, hi], [yi, yi], color=col, lw=1.8, zorder=3)
            ax1.scatter([md], [yi], color=col, s=28, zorder=4)
        ax1.text(x_txt, yi, _fmt_p_short(c["p_holm"]), va="center", ha="left", fontsize=9.0, color=INK)

    ax1.set_yticks(yp)
    ax1.set_yticklabels([short_names[(c["prob_key"], c["contrast"])] for c in pairs])
    ax1.set_xlim(x_min, x_max)
    ax1.set_ylim(-0.6, len(pairs) - 0.4)
    ax1.set_xlabel("Paired mean gap diff. (%, 95% CI)")
    min_p = min(c["p_holm"] for c in pairs)
    title_b = (
        f"All 9 pairwise Holm p >= {min_p:.2f} (null)"
        if min_p >= 0.05
        else f"All 9 pairwise contrasts (min Holm p={min_p:.2g})"
    )
    add_panel_header(ax1, "b", title_b, x_title=0.11, y=1.04)

    save_editorial_png(fig, ASSETS / "constraint_handling_ablation.png")


def make_fig5_small_budget_tuning(mc: dict) -> None:
    apply_editorial_rc()
    sb = json.loads((RESULTS / "small_budget_tuning.json").read_text(encoding="utf-8"))
    sums = sb["summaries"]

    fig = plt.figure(figsize=(194 * MM, 86 * MM), dpi=600)
    gs = fig.add_gridspec(1, 2, left=0.155, right=0.985, bottom=0.15, top=0.835, wspace=0.32, width_ratios=[1.08, 1.0])

    probs = [
        ("aop_ozonation", "Simulated AOP\n(4-D, 3 constr.)"),
        ("zdt1", "ZDT1\n(8-D boundary)"),
        ("zdt3", "ZDT3\n(8-D disconn.)"),
        ("shifted_rotated_zdt1", "Rot. ZDT1\n(8-D interior)"),
    ]
    yp = np.arange(len(probs))[::-1] * 1.25

    # Panel (a): Default vs Tuned vs Fixed SA-NSGA-II at 220 evaluations
    ax0 = fig.add_subplot(gs[0, 0])
    style_panel_horizontal(ax0)
    for yi, (pk, _) in zip(yp, probs):
        s = sums[pk]
        ax0.axhspan(yi - 0.48, yi + 0.48, color=ROW_STRIPE if int(round(yi / 1.25)) % 2 == 0 else "white", zorder=0)
        ns_d = s["NSGA-II default"]["mean_hv_ratio_pct"]
        ns_t = s["NSGA-II tuned"]["mean_hv_ratio_pct"]
        mo_d = s["MOEA/D default"]["mean_hv_ratio_pct"]
        mo_t = s["MOEA/D tuned"]["mean_hv_ratio_pct"]
        sa_f = s["SA-NSGA-II fixed"]["mean_hv_ratio_pct"]

        ax0.plot([ns_d, ns_t], [yi + 0.22, yi + 0.22], color=C_BLUE, lw=1.5, zorder=3)
        ax0.scatter([ns_d], [yi + 0.22], color="white", edgecolors=C_BLUE, linewidths=1.2, s=26, zorder=4, label="Default (pop=80)" if yi == yp[0] else None)
        ax0.scatter([ns_t], [yi + 0.22], color=C_BLUE, s=30, zorder=5, label="Tuned NSGA-II" if yi == yp[0] else None)

        ax0.plot([mo_d, mo_t], [yi - 0.02, yi - 0.02], color=C_BRONZE, lw=1.5, zorder=3)
        ax0.scatter([mo_d], [yi - 0.02], color="white", edgecolors=C_BRONZE, linewidths=1.2, s=26, zorder=4)
        ax0.scatter([mo_t], [yi - 0.02], color=C_BRONZE, marker="s", s=28, zorder=5, label="Tuned MOEA/D" if yi == yp[0] else None)

        ax0.scatter([sa_f], [yi - 0.24], color=C_BURGUNDY, marker="D", s=34, zorder=6, label="SA-NSGA-II (fixed)" if yi == yp[0] else None)

    ax0.set_yticks(yp)
    ax0.set_yticklabels([p[1] for p in probs])
    ax0.set_xlim(-3, 106)
    ax0.set_ylim(-0.65, yp[0] + 1.38)
    ax0.set_xlabel("Mean feasible HV ratio at 220 evals (%)")
    ax0.legend(loc="upper left", bbox_to_anchor=(0.0, 1.02), ncol=2, frameon=False, fontsize=9.0, columnspacing=0.65, handletextpad=0.28)
    add_panel_header(ax0, "a", "Before/after baseline tuning", x_title=0.12, y=1.05)

    # Panel (b): Paired mean HV advantage over stronger tuned baseline (95% CI + Holm p)
    ax1 = fig.add_subplot(gs[0, 1])
    style_panel_horizontal(ax1)
    ht_by_p = {h["problem"]: h for h in mc["heldout_small_budget_holm_tests"]}
    max_p = max(h["p_holm"] for h in mc["heldout_small_budget_holm_tests"])
    ax1.axvline(0.0, color=REF_LINE, lw=1.0, ls="--", zorder=2)
    for yi, (pk, _) in zip(yp, probs):
        ax1.axhspan(yi - 0.42, yi + 0.42, color=HERO_WASH if pk == "aop_ozonation" else ROW_STRIPE, zorder=0)
        h = ht_by_p[pk]
        md = h["mean_delta_pp"]
        lo, hi = h["ci95_pp"]
        wins = h["sa_wins"]
        ax1.plot([lo, hi], [yi, yi], color=C_BURGUNDY, lw=2.0, zorder=3)
        ax1.scatter([md], [yi], color=C_BURGUNDY, s=36, zorder=4)
        txt_x = hi + 2.2 if hi < 56 else md - 2.0
        txt_ha = "left" if hi < 56 else "right"
        txt_y = yi if hi < 56 else yi + 0.28
        ax1.text(txt_x, txt_y, f"{md:+.1f} pp ({wins}/20)", va="center", ha=txt_ha, fontsize=9.0, color=INK)

    ax1.set_yticks(yp)
    ax1.set_yticklabels(["AOP", "ZDT1", "ZDT3", "Rot. ZDT1"])
    ax1.set_xlim(-4, 96)
    ax1.set_ylim(-0.65, yp[0] + 1.38)
    ax1.set_xlabel("SA minus tuned baseline (pp, 95% CI)")
    add_panel_header(ax1, "b", f"Paired gain (Holm p <= {max_p:.1e})", x_title=0.12, y=1.05)

    save_editorial_png(fig, ASSETS / "small_budget_tuning.png")


def main() -> None:
    mc = json.loads((RESULTS / "matched_controls.json").read_text(encoding="utf-8"))
    make_fig1_truss_and_matched_so(mc)
    make_fig2_convergence(mc)
    make_fig3_pareto_and_moo_ablation(mc)
    make_fig4_constraint_handlers(mc)
    make_fig5_small_budget_tuning(mc)


if __name__ == "__main__":
    main()
