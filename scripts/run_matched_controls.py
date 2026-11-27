"""Run budget-matched single-objective controls, MOO component ablations, wall-clock timings, and Holm-adjusted paired tests."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import os
import platform
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

if hasattr(platform, "_wmi"):
    platform._wmi = None

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import evoopt as eo
from evoopt.editorial_style import holm_adjust, paired_bootstrap_ci

SEEDS_20 = list(range(1000, 1020))
SO_PROBLEMS = ("three_bar_truss", "tension_compression_spring", "pressure_vessel")
SO_BUDGET = 160
MOO_BUDGET = 220
SA_MOO_CFG = {"n_init": 40, "infill_per_iter": 12, "inner_pop_size": 52, "inner_max_evals": 728}


def _wilcoxon_two_sided(x: np.ndarray, y: np.ndarray) -> float:
    diff = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    diff = diff[np.isfinite(diff)]
    if len(diff) == 0 or np.allclose(diff, 0.0):
        return 1.0
    res = wilcoxon(diff, zero_method="wilcox", alternative="two-sided", mode="auto")
    return float(res.pvalue)


def _so_worker(job: Tuple[str, str, int]) -> Dict[str, Any]:
    prob_key, alg, seed = job
    prob = eo.get_problem(prob_key)
    t0 = time.perf_counter()
    if alg == "SA-HEOA":
        opt = eo.SurrogateAssistedHEOA(
            max_evals=SO_BUDGET, n_init=24, surrogate_type="gp", infill_per_iter=6, seed=seed
        )
    elif alg == "HEOA_160":
        opt = eo.HEOA(pop_size=16, max_evals=SO_BUDGET, constraint_handler="deb", seed=seed)
    elif alg == "DE_160":
        opt = eo.DE(pop_size=16, max_evals=SO_BUDGET, constraint_handler="deb", seed=seed)
    elif alg == "PSO_160":
        opt = eo.PSO(pop_size=16, max_evals=SO_BUDGET, constraint_handler="deb", seed=seed)
    else:
        raise ValueError(alg)
    res = opt.optimize(prob)
    elapsed = time.perf_counter() - t0
    rel_gap = 100.0 * abs(res.f_best - prob.f_opt) / max(abs(prob.f_opt), 1e-12)
    return {
        "prob_key": prob_key,
        "problem": prob.name,
        "f_opt": float(prob.f_opt),
        "algorithm": alg,
        "seed": seed,
        "n_evals": int(res.n_evals),
        "is_feasible": bool(res.is_feasible),
        "f_best": float(res.f_best),
        "rel_gap_pct": float(rel_gap),
        "wall_sec": float(elapsed),
        "evaluated_X": res.evaluated_X.tolist() if seed == 1000 and prob_key == "three_bar_truss" else None,
    }


def _handler_worker(job: Tuple[str, str, int]) -> Dict[str, Any]:
    prob_key, handler, seed = job
    prob = eo.get_problem(prob_key)
    res = eo.HEOA(pop_size=50, max_evals=1500, constraint_handler=handler, seed=seed).optimize(prob)
    rel_gap = 100.0 * abs(res.f_best - prob.f_opt) / max(abs(prob.f_opt), 1e-12)
    return {
        "prob_key": prob_key,
        "handler": handler,
        "seed": seed,
        "is_feasible": bool(res.is_feasible),
        "f_best": float(res.f_best),
        "rel_gap_pct": float(rel_gap),
    }


def _build_moo_problem(key: str) -> eo.MultiObjectiveProblem:
    if key == "aop_ozonation":
        return eo.AOPOzonationKineticsMOO()
    if key == "shifted_rotated_zdt1":
        return eo.ShiftedRotatedZDT1(dim=8, center=0.35, rotation_seed=2026)
    if key == "zdt1":
        return eo.ZDT1(dim=8)
    if key == "zdt3":
        return eo.ZDT3(dim=8)
    raise ValueError(key)


def _moo_ablation_worker(job: Tuple[str, str, Dict[str, Any], int]) -> Dict[str, Any]:
    prob_key, variant, cfg, seed = job
    prob = _build_moo_problem(prob_key)
    pf_ref = prob.pareto_front(n_points=250)
    hv_ref = eo.compute_hypervolume(pf_ref, prob.ref_point)
    t0 = time.perf_counter()
    if variant == "SA_full":
        opt = eo.SurrogateAssistedNSGA2(max_evals=MOO_BUDGET, seed=seed, kappa_scale=1.0, beta_g_scale=1.0, **SA_MOO_CFG)
    elif variant == "SA_no_beta_g":
        opt = eo.SurrogateAssistedNSGA2(max_evals=MOO_BUDGET, seed=seed, kappa_scale=1.0, beta_g_scale=0.0, **SA_MOO_CFG)
    elif variant == "SA_gp_mean":
        opt = eo.SurrogateAssistedNSGA2(max_evals=MOO_BUDGET, seed=seed, kappa_scale=0.0, beta_g_scale=0.0, **SA_MOO_CFG)
    elif variant == "Tuned_MOEAD":
        opt = eo.MOEAD(max_evals=MOO_BUDGET, seed=seed, **cfg)
    elif variant == "Tuned_NSGA2":
        opt = eo.NSGA2(max_evals=MOO_BUDGET, seed=seed, **cfg)
    else:
        raise ValueError(variant)
    res = opt.optimize(prob, track_hv=False)
    elapsed = time.perf_counter() - t0
    feas = eo.compute_cv(res.G_pareto) <= 0.0
    front = res.F_pareto[feas]
    hv = eo.compute_hypervolume(front, prob.ref_point)
    return {
        "prob_key": prob_key,
        "variant": variant,
        "seed": seed,
        "n_evals": int(res.n_evals),
        "feasible_front": bool(len(front) > 0),
        "n_pareto": int(len(front)),
        "hv_ratio_pct": float(100.0 * hv / hv_ref),
        "igd": float(eo.compute_igd(front, pf_ref, normalize=False)) if len(front) > 0 else None,
        "wall_sec": float(elapsed),
    }


def main() -> None:
    t0 = time.perf_counter()
    tuning_json = json.loads((ROOT / "results" / "small_budget_tuning.json").read_text(encoding="utf-8"))
    selections = tuning_json["selections"]

    so_algs = ("SA-HEOA", "HEOA_160", "DE_160", "PSO_160")
    so_jobs = [(p, a, s) for p in SO_PROBLEMS for a in so_algs for s in SEEDS_20]
    handler_jobs = [(p, h, s) for p in SO_PROBLEMS for h in ("deb", "epsilon", "penalty") for s in range(20)]

    moo_probs = ("aop_ozonation", "shifted_rotated_zdt1")
    moo_jobs: List[Tuple[str, str, Dict[str, Any], int]] = []
    for p in moo_probs:
        for v in ("SA_full", "SA_no_beta_g", "SA_gp_mean"):
            moo_jobs.extend((p, v, {}, s) for s in SEEDS_20)
        moo_jobs.extend((p, "Tuned_MOEAD", selections[p]["MOEA/D"]["parameters"], s) for s in SEEDS_20)
        moo_jobs.extend((p, "Tuned_NSGA2", selections[p]["NSGA-II"]["parameters"], s) for s in SEEDS_20)

    n_workers = min(6, os.cpu_count() or 4)
    print(f"[Matched Controls] Running {len(so_jobs)} SO + {len(handler_jobs)} handler + {len(moo_jobs)} MOO jobs on {n_workers} workers...")
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        so_rows = list(pool.map(_so_worker, so_jobs))
        handler_rows = list(pool.map(_handler_worker, handler_jobs))
        moo_rows = list(pool.map(_moo_ablation_worker, moo_jobs))

    # 1. Summarize matched 160-eval single-objective controls + Holm adjustment
    so_summary: Dict[str, Any] = {}
    so_contrasts: List[Dict[str, Any]] = []
    sample_trajectories: Dict[str, Any] = {}
    for p in SO_PROBLEMS:
        so_summary[p] = {}
        for a in so_algs:
            sub = sorted([r for r in so_rows if r["prob_key"] == p and r["algorithm"] == a], key=lambda r: r["seed"])
            feas = [r for r in sub if r["is_feasible"]]
            f_vals = [r["f_best"] for r in feas]
            gaps = [r["rel_gap_pct"] for r in feas]
            walls = [r["wall_sec"] for r in sub]
            so_summary[p][a] = {
                "n_seeds": len(sub),
                "n_evals": SO_BUDGET,
                "feasibility_pct": 100.0 * len(feas) / len(sub),
                "best_f": float(np.min(f_vals)) if feas else None,
                "median_f": float(np.median(f_vals)) if feas else None,
                "mean_f": float(np.mean(f_vals)) if feas else None,
                "sd_f": float(np.std(f_vals, ddof=1)) if len(feas) > 1 else 0.0,
                "median_rel_gap_pct": float(np.median(gaps)) if feas else None,
                "mean_rel_gap_pct": float(np.mean(gaps)) if feas else None,
                "mean_wall_sec": float(np.mean(walls)),
                "sd_wall_sec": float(np.std(walls, ddof=1)),
                "per_seed_rel_gap_pct": [r["rel_gap_pct"] if r["is_feasible"] else None for r in sub],
            }
            for r in sub:
                if r["evaluated_X"] is not None:
                    sample_trajectories[a] = r["evaluated_X"]

        sa_sub = {r["seed"]: r for r in so_rows if r["prob_key"] == p and r["algorithm"] == "SA-HEOA"}
        for base_alg in ("HEOA_160", "DE_160", "PSO_160"):
            b_sub = {r["seed"]: r for r in so_rows if r["prob_key"] == p and r["algorithm"] == base_alg}
            paired_seeds = [s for s in SEEDS_20 if sa_sub[s]["is_feasible"] and b_sub[s]["is_feasible"]]
            # Negative diff means SA-HEOA achieved LOWER (better) relative gap than baseline
            diffs = np.array([sa_sub[s]["rel_gap_pct"] - b_sub[s]["rel_gap_pct"] for s in paired_seeds], dtype=float)
            mean_d, lo_d, hi_d = paired_bootstrap_ci(diffs, n_boot=10000, seed=2026)
            raw_p = _wilcoxon_two_sided(
                np.array([sa_sub[s]["rel_gap_pct"] for s in paired_seeds]),
                np.array([b_sub[s]["rel_gap_pct"] for s in paired_seeds]),
            )
            so_contrasts.append({
                "prob_key": p,
                "contrast": f"SA-HEOA minus {base_alg} (rel_gap_pct)",
                "n_both_feasible": len(paired_seeds),
                "sa_feasible": sum(sa_sub[s]["is_feasible"] for s in SEEDS_20),
                "baseline_feasible": sum(b_sub[s]["is_feasible"] for s in SEEDS_20),
                "mean_diff_rel_gap_pct": mean_d,
                "ci95_rel_gap_pct": [lo_d, hi_d],
                "sa_wins_on_both_feasible": int(np.sum(diffs < 0.0)),
                "p_raw": raw_p,
            })

    adj_so = holm_adjust([c["p_raw"] for c in so_contrasts])
    for c, pa in zip(so_contrasts, adj_so):
        c["p_holm"] = pa

    # 2. Handler paired tests (1500 evals, 20 seeds)
    handler_summary: Dict[str, Any] = {}
    handler_contrasts: List[Dict[str, Any]] = []
    for p in SO_PROBLEMS:
        handler_summary[p] = {}
        by_h = {}
        for h in ("deb", "epsilon", "penalty"):
            sub = sorted([r for r in handler_rows if r["prob_key"] == p and r["handler"] == h], key=lambda r: r["seed"])
            by_h[h] = sub
            gaps = [r["rel_gap_pct"] for r in sub]
            handler_summary[p][h] = {
                "median_rel_gap_pct": float(np.median(gaps)),
                "mean_rel_gap_pct": float(np.mean(gaps)),
                "sd_rel_gap_pct": float(np.std(gaps, ddof=1)),
                "per_seed_rel_gap_pct": gaps,
            }
        for h1, h2 in (("epsilon", "deb"), ("penalty", "deb"), ("epsilon", "penalty")):
            g1 = np.array([r["rel_gap_pct"] for r in by_h[h1]])
            g2 = np.array([r["rel_gap_pct"] for r in by_h[h2]])
            md, lo, hi = paired_bootstrap_ci(g1 - g2, n_boot=10000, seed=2026)
            handler_contrasts.append({
                "prob_key": p,
                "contrast": f"{h1} minus {h2}",
                "mean_diff_rel_gap_pct": md,
                "ci95_rel_gap_pct": [lo, hi],
                "p_raw": _wilcoxon_two_sided(g1, g2),
            })
    for c, pa in zip(handler_contrasts, holm_adjust([x["p_raw"] for x in handler_contrasts])):
        c["p_holm"] = pa

    # 3. MOO 220-eval component ablation + Holm adjustment
    moo_summary: Dict[str, Any] = {}
    moo_contrasts: List[Dict[str, Any]] = []
    variants = ("SA_full", "SA_no_beta_g", "SA_gp_mean", "Tuned_MOEAD", "Tuned_NSGA2")
    for p in moo_probs:
        moo_summary[p] = {}
        by_v = {}
        for v in variants:
            sub = sorted([r for r in moo_rows if r["prob_key"] == p and r["variant"] == v], key=lambda r: r["seed"])
            by_v[v] = sub
            hvs = [r["hv_ratio_pct"] for r in sub]
            igds = [r["igd"] for r in sub if r["igd"] is not None]
            walls = [r["wall_sec"] for r in sub]
            moo_summary[p][v] = {
                "n_seeds": len(sub),
                "feasible_runs": int(sum(r["feasible_front"] for r in sub)),
                "mean_hv_ratio_pct": float(np.mean(hvs)),
                "sd_hv_ratio_pct": float(np.std(hvs, ddof=1)),
                "median_hv_ratio_pct": float(np.median(hvs)),
                "mean_igd_feasible": float(np.mean(igds)) if igds else None,
                "mean_wall_sec": float(np.mean(walls)),
                "sd_wall_sec": float(np.std(walls, ddof=1)),
                "per_seed_hv_ratio_pct": hvs,
            }
        full_hv = np.array([r["hv_ratio_pct"] for r in by_v["SA_full"]])
        for other in ("SA_no_beta_g", "SA_gp_mean", "Tuned_MOEAD", "Tuned_NSGA2"):
            oth_hv = np.array([r["hv_ratio_pct"] for r in by_v[other]])
            diffs = full_hv - oth_hv
            md, lo, hi = paired_bootstrap_ci(diffs, n_boot=10000, seed=2026)
            moo_contrasts.append({
                "prob_key": p,
                "contrast": f"SA_full minus {other} (HV %)",
                "mean_delta_pp": md,
                "ci95_pp": [lo, hi],
                "full_wins": int(np.sum(diffs > 0.0)),
                "p_raw": _wilcoxon_two_sided(full_hv, oth_hv),
            })
    for c, pa in zip(moo_contrasts, holm_adjust([x["p_raw"] for x in moo_contrasts])):
        c["p_holm"] = pa

    # 4. Holm-adjusted Wilcoxon tests on the 4 held-out small_budget_tuning problems
    heldout_tests: List[Dict[str, Any]] = []
    test_runs = tuning_json["test_runs"]
    for p in ("aop_ozonation", "zdt1", "zdt3", "shifted_rotated_zdt1"):
        sa_r = sorted([r for r in test_runs if r["problem"] == p and r["algorithm"] == "SA-NSGA-II"], key=lambda r: r["seed"])
        ns_t = sorted([r for r in test_runs if r["problem"] == p and r["algorithm"] == "NSGA-II" and r["configuration"] == "tuned"], key=lambda r: r["seed"])
        mo_t = sorted([r for r in test_runs if r["problem"] == p and r["algorithm"] == "MOEA/D" and r["configuration"] == "tuned"], key=lambda r: r["seed"])
        best_name, best_rows = ("MOEA/D tuned", mo_t) if np.mean([r["hv_ratio_pct"] for r in mo_t]) >= np.mean([r["hv_ratio_pct"] for r in ns_t]) else ("NSGA-II tuned", ns_t)
        a_hv = np.array([r["hv_ratio_pct"] for r in sa_r])
        b_hv = np.array([r["hv_ratio_pct"] for r in best_rows])
        md, lo, hi = paired_bootstrap_ci(a_hv - b_hv, n_boot=10000, seed=20261119)
        heldout_tests.append({
            "problem": p,
            "stronger_tuned_baseline": best_name,
            "sa_mean_hv_pct": float(np.mean(a_hv)),
            "baseline_mean_hv_pct": float(np.mean(b_hv)),
            "mean_delta_pp": md,
            "ci95_pp": [lo, hi],
            "sa_wins": int(np.sum(a_hv > b_hv)),
            "p_raw": _wilcoxon_two_sided(a_hv, b_hv),
        })
    for c, pa in zip(heldout_tests, holm_adjust([x["p_raw"] for x in heldout_tests])):
        c["p_holm"] = pa

    out = {
        "seeds": SEEDS_20,
        "so_matched_160_summary": so_summary,
        "so_matched_160_contrasts": so_contrasts,
        "so_sample_trajectories_seed1000_truss": sample_trajectories,
        "handler_1500_summary": handler_summary,
        "handler_1500_contrasts": handler_contrasts,
        "moo_220_component_ablation": moo_summary,
        "moo_220_component_contrasts": moo_contrasts,
        "heldout_small_budget_holm_tests": heldout_tests,
    }
    out_path = ROOT / "results" / "matched_controls.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[Matched Controls] Saved {out_path} in {time.perf_counter() - t0:.1f}s")
    for c in so_contrasts:
        print(f"  SO {c['prob_key']} | {c['contrast']}: {c['mean_diff_rel_gap_pct']:+.3f}% [{c['ci95_rel_gap_pct'][0]:+.3f}, {c['ci95_rel_gap_pct'][1]:+.3f}] | feas {c['sa_feasible']}/{c['baseline_feasible']} | Holm p={c['p_holm']:.4g}")
    for c in moo_contrasts:
        print(f"  MOO {c['prob_key']} | {c['contrast']}: {c['mean_delta_pp']:+.2f} pp [{c['ci95_pp'][0]:+.2f}, {c['ci95_pp'][1]:+.2f}] | Holm p={c['p_holm']:.4g}")


if __name__ == "__main__":
    main()
