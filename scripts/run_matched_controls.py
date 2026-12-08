"""Run budget-matched single-objective controls (incl. dev-seed pop tuning & DEns), MOO component ablations, wall-clock timings, and Holm-adjusted paired tests."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import platform
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

if sys.platform == "win32" and hasattr(platform, "_wmi"):
    # Avoid Windows WMI serialization hangs in spawned multiprocessing workers
    platform._wmi = None

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
from scipy.stats import rankdata, wilcoxon
from threadpoolctl import threadpool_limits
import torch

torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import evoopt as eo
from evoopt.editorial_style import holm_adjust, paired_bootstrap_ci

SO_DEV_SEEDS = list(range(100, 108))
SEEDS_20 = list(range(1000, 1020))
HANDLER_SEEDS = list(range(20))
SO_PROBLEMS = ("three_bar_truss", "tension_compression_spring", "pressure_vessel")
SO_BUDGET = 160
SO_POP_GRID = (8, 12, 16, 20, 24, 32)
SA_SO_CFG = {
    "n_init": 24,
    "infill_per_iter": 6,
    "inner_pop_size": 32,
    "inner_max_evals": 384,
}

MOO_BUDGET = 220
SA_MOO_CFG = {"n_init": 40, "infill_per_iter": 12, "inner_pop_size": 52, "inner_max_evals": 728}
REF_FRONT_POINTS = 1000
BOOTSTRAP_SEED = 2026


def _init_worker() -> None:
    threadpool_limits(limits=1)
    torch.set_num_threads(1)


def _wilcoxon_two_sided(x: np.ndarray, y: np.ndarray) -> float:
    diff = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    diff = diff[np.isfinite(diff)]
    if len(diff) == 0 or np.allclose(diff, 0.0):
        return 1.0
    res = wilcoxon(diff, zero_method="wilcox", alternative="two-sided", mode="auto")
    return float(res.pvalue)


def _deb_is_better_run(a: Dict[str, Any], b: Dict[str, Any]) -> int:
    """Return +1 if run a beats run b under Deb feasibility rules, -1 if b beats a, 0 on tie."""
    fa, fb = bool(a["is_feasible"]), bool(b["is_feasible"])
    if fa and not fb:
        return 1
    if fb and not fa:
        return -1
    if fa and fb:
        ga, gb = float(a["rel_gap_pct"]), float(b["rel_gap_pct"])
        if abs(ga - gb) <= 1e-12:
            return 0
        return 1 if ga < gb else -1
    cva, cvb = float(a["cv_best"]), float(b["cv_best"])
    if abs(cva - cvb) > 1e-12:
        return 1 if cva < cvb else -1
    f_a, f_b = float(a["f_best"]), float(b["f_best"])
    if abs(f_a - f_b) <= 1e-12:
        return 0
    return 1 if f_a < f_b else -1


def _deb_lexicographic_wilcoxon(
    runs_a: Sequence[Dict[str, Any]],
    runs_b: Sequence[Dict[str, Any]],
) -> Tuple[float, str, int]:
    """Compute paired two-sided Wilcoxon p-value without survivor-bias dropping.

    When all paired seeds are feasible for both methods, uses raw relative gaps.
    When any seed is infeasible for either method, maps all 2*N runs to pooled
    Deb lexicographic ranks (feasible < infeasible; feasible ordered by rel_gap_pct;
    infeasible ordered by cv_best then f_best) so all N seeds enter Wilcoxon cleanly.
    """
    assert len(runs_a) == len(runs_b)
    n = len(runs_a)
    a_wins_deb = sum(1 for a, b in zip(runs_a, runs_b) if _deb_is_better_run(a, b) > 0)
    all_feas = all(bool(a["is_feasible"]) and bool(b["is_feasible"]) for a, b in zip(runs_a, runs_b))
    if all_feas:
        ga = np.array([float(a["rel_gap_pct"]) for a in runs_a], dtype=np.float64)
        gb = np.array([float(b["rel_gap_pct"]) for b in runs_b], dtype=np.float64)
        return _wilcoxon_two_sided(ga, gb), "rel_gap_pct", int(a_wins_deb)

    # Pooled Deb lexicographic ranking across all 2*n runs (lower rank = better)
    pooled = list(runs_a) + list(runs_b)
    keys = [
        (
            0 if r["is_feasible"] else 1,
            0.0 if r["is_feasible"] else round(float(r["cv_best"]), 12),
            round(float(r["rel_gap_pct"]) if r["is_feasible"] else float(r["f_best"]), 12),
        )
        for r in pooled
    ]
    # Map distinct lexicographic tuples to dense integer ordinals, then apply average tie ranks
    uniq_sorted = sorted(set(keys))
    key_to_ord = {k: i for i, k in enumerate(uniq_sorted)}
    ords = np.array([key_to_ord[k] for k in keys], dtype=np.float64)
    ranks = rankdata(ords, method="average")
    ra = ranks[:n]
    rb = ranks[n:]
    return _wilcoxon_two_sided(ra, rb), "deb_lexicographic_rank", int(a_wins_deb)


def _so_worker(job: Tuple[str, str, int, int]) -> Dict[str, Any]:
    prob_key, alg, pop_size, seed = job
    prob = eo.get_problem(prob_key)
    t0 = time.perf_counter()
    if alg == "SA-HEOA":
        opt = eo.SurrogateAssistedHEOA(
            max_evals=SO_BUDGET, surrogate_type="gp", seed=seed, **SA_SO_CFG
        )
    elif alg == "SA-HEOA-DEns":
        opt = eo.SurrogateAssistedHEOA(
            max_evals=SO_BUDGET, surrogate_type="deep_ensemble", seed=seed, **SA_SO_CFG
        )
    elif alg == "HEOA_160":
        opt = eo.HEOA(pop_size=pop_size, max_evals=SO_BUDGET, constraint_handler="deb", seed=seed)
    elif alg == "DE_160":
        opt = eo.DE(pop_size=pop_size, max_evals=SO_BUDGET, constraint_handler="deb", seed=seed)
    elif alg == "PSO_160":
        opt = eo.PSO(pop_size=pop_size, max_evals=SO_BUDGET, constraint_handler="deb", seed=seed)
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
        "pop_size": int(pop_size),
        "seed": int(seed),
        "n_evals": int(res.n_evals),
        "is_feasible": bool(res.is_feasible),
        "cv_best": float(res.cv_best),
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
        "seed": int(seed),
        "is_feasible": bool(res.is_feasible),
        "cv_best": float(res.cv_best),
        "f_best": float(res.f_best),
        "rel_gap_pct": float(rel_gap),
    }


def _moo_ablation_worker(job: Tuple[str, str, Dict[str, Any], int]) -> Dict[str, Any]:
    prob_key, variant, cfg, seed = job
    prob = eo.build_moo_benchmark(prob_key)
    pf_ref, hv_ref = eo.reference_front_and_hv(prob_key, n_points=REF_FRONT_POINTS)
    t0 = time.perf_counter()
    if variant == "SA_full":
        opt = eo.SurrogateAssistedNSGA2(
            max_evals=MOO_BUDGET, seed=seed, kappa_scale=1.0, beta_g_scale=1.0, **SA_MOO_CFG
        )
    elif variant == "SA_no_beta_g":
        opt = eo.SurrogateAssistedNSGA2(
            max_evals=MOO_BUDGET, seed=seed, kappa_scale=1.0, beta_g_scale=0.0, **SA_MOO_CFG
        )
    elif variant == "SA_gp_mean":
        opt = eo.SurrogateAssistedNSGA2(
            max_evals=MOO_BUDGET, seed=seed, kappa_scale=0.0, beta_g_scale=0.0, **SA_MOO_CFG
        )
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
        "seed": int(seed),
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

    n_workers = min(4, os.cpu_count() or 2)

    # 0. Small-budget development-seed (100-107) population tuning for SO 160-eval direct baselines
    so_direct_algs = ("HEOA_160", "DE_160", "PSO_160")
    so_dev_jobs = [
        (p, a, pop, s)
        for p in SO_PROBLEMS
        for a in so_direct_algs
        for pop in SO_POP_GRID
        for s in SO_DEV_SEEDS
    ]
    print(f"[Matched Controls] Tuning SO 160-eval direct baselines ({len(so_dev_jobs)} dev runs on seeds 100-107)...", flush=True)
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as pool:
        so_dev_rows = list(pool.map(_so_worker, so_dev_jobs, chunksize=4))

    so_tuned_pop: Dict[str, Dict[str, int]] = {}
    so_dev_scores: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for p in SO_PROBLEMS:
        so_tuned_pop[p] = {}
        so_dev_scores[p] = {}
        for a in so_direct_algs:
            scores = []
            for pop in SO_POP_GRID:
                sub = [r for r in so_dev_rows if r["prob_key"] == p and r["algorithm"] == a and r["pop_size"] == pop]
                feas = [r for r in sub if r["is_feasible"]]
                feas_rate = len(feas) / len(sub)
                med_gap = float(np.median([r["rel_gap_pct"] for r in feas])) if feas else float("inf")
                med_cv = float(np.median([r["cv_best"] for r in sub]))
                scores.append({
                    "pop_size": pop,
                    "feasibility_pct": 100.0 * feas_rate,
                    "median_rel_gap_pct": med_gap if np.isfinite(med_gap) else None,
                    "median_cv": med_cv,
                })
            so_dev_scores[p][a] = scores
            best_entry = min(
                scores,
                key=lambda sc: (
                    -sc["feasibility_pct"],
                    sc["median_rel_gap_pct"] if sc["median_rel_gap_pct"] is not None else float("inf"),
                    sc["median_cv"],
                    abs(sc["pop_size"] - 16),
                ),
            )
            so_tuned_pop[p][a] = int(best_entry["pop_size"])

    print(f"  SO 160-eval dev-tuned pop_sizes: {json.dumps(so_tuned_pop)}", flush=True)

    # 1. Held-out 160-eval matched SO runs (including SA-HEOA-DEns under identical 160-eval config)
    so_algs = ("SA-HEOA", "SA-HEOA-DEns", "HEOA_160", "DE_160", "PSO_160")
    so_jobs = []
    for p in SO_PROBLEMS:
        for a in so_algs:
            pop = SA_SO_CFG["n_init"] if a.startswith("SA-") else so_tuned_pop[p][a]
            so_jobs.extend((p, a, pop, s) for s in SEEDS_20)

    handler_jobs = [
        (p, h, s) for p in SO_PROBLEMS for h in ("deb", "epsilon", "penalty") for s in HANDLER_SEEDS
    ]

    # Exclude tautological SA_no_beta_g on unconstrained shifted_rotated_zdt1 (n_constraints == 0)
    moo_probs = ("aop_ozonation", "shifted_rotated_zdt1")
    moo_variants_by_prob = {
        "aop_ozonation": ("SA_full", "SA_no_beta_g", "SA_gp_mean", "Tuned_MOEAD", "Tuned_NSGA2"),
        "shifted_rotated_zdt1": ("SA_full", "SA_gp_mean", "Tuned_MOEAD", "Tuned_NSGA2"),
    }
    moo_jobs: List[Tuple[str, str, Dict[str, Any], int]] = []
    for p in moo_probs:
        for v in moo_variants_by_prob[p]:
            if v == "Tuned_MOEAD":
                cfg = selections[p]["MOEA/D"]["parameters"]
            elif v == "Tuned_NSGA2":
                cfg = selections[p]["NSGA-II"]["parameters"]
            else:
                cfg = {}
            moo_jobs.extend((p, v, cfg, s) for s in SEEDS_20)

    print(
        f"[Matched Controls] Running {len(so_jobs)} SO + {len(handler_jobs)} handler + "
        f"{len(moo_jobs)} MOO jobs on {n_workers} workers...",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as pool:
        so_rows = list(pool.map(_so_worker, so_jobs))
        print(f"  [1/3] Matched SO 160-eval runs complete ({time.perf_counter() - t0:.1f}s).", flush=True)
        handler_rows = list(pool.map(_handler_worker, handler_jobs))
        print(f"  [2/3] Handler 1500-eval runs complete ({time.perf_counter() - t0:.1f}s).", flush=True)
        moo_rows = list(pool.map(_moo_ablation_worker, moo_jobs))
        print(f"  [3/3] MOO 220-eval component runs complete ({time.perf_counter() - t0:.1f}s).", flush=True)

    # 1. Summarize matched 160-eval single-objective controls + Deb-lexicographic Holm adjustment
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
            # Full-sample median treating infeasible as +inf (unbiased when >= 50% feasible)
            all_gaps_inf = sorted(r["rel_gap_pct"] if r["is_feasible"] else float("inf") for r in sub)
            med_all_raw = float(np.median(all_gaps_inf))
            so_summary[p][a] = {
                "n_seeds": len(sub),
                "n_evals": SO_BUDGET,
                "pop_size": sub[0]["pop_size"],
                "feasibility_pct": 100.0 * len(feas) / len(sub),
                "best_f": float(np.min(f_vals)) if feas else None,
                "median_f": float(np.median(f_vals)) if feas else None,
                "mean_f": float(np.mean(f_vals)) if feas else None,
                "sd_f": float(np.std(f_vals, ddof=1)) if len(feas) > 1 else 0.0,
                "median_rel_gap_pct": float(np.median(gaps)) if feas else None,
                "all_seeds_median_rel_gap_pct": med_all_raw if np.isfinite(med_all_raw) else None,
                "mean_rel_gap_pct": float(np.mean(gaps)) if feas else None,
                "mean_wall_sec": float(np.mean(walls)),
                "sd_wall_sec": float(np.std(walls, ddof=1)),
                "per_seed_rel_gap_pct": [r["rel_gap_pct"] if r["is_feasible"] else None for r in sub],
                "per_seed_cv": [r["cv_best"] for r in sub],
            }
            for r in sub:
                if r["evaluated_X"] is not None:
                    sample_trajectories[a] = r["evaluated_X"]

        sa_sub = {r["seed"]: r for r in so_rows if r["prob_key"] == p and r["algorithm"] == "SA-HEOA"}
        sa_ordered = [sa_sub[s] for s in SEEDS_20]
        for base_alg in ("SA-HEOA-DEns", "HEOA_160", "DE_160", "PSO_160"):
            b_sub = {r["seed"]: r for r in so_rows if r["prob_key"] == p and r["algorithm"] == base_alg}
            b_ordered = [b_sub[s] for s in SEEDS_20]
            paired_seeds = [s for s in SEEDS_20 if sa_sub[s]["is_feasible"] and b_sub[s]["is_feasible"]]
            raw_p, wilcox_method, sa_wins_all = _deb_lexicographic_wilcoxon(sa_ordered, b_ordered)
            if paired_seeds:
                diffs = np.array([sa_sub[s]["rel_gap_pct"] - b_sub[s]["rel_gap_pct"] for s in paired_seeds], dtype=float)
                mean_d, lo_d, hi_d = paired_bootstrap_ci(diffs, n_boot=10000, seed=BOOTSTRAP_SEED)
                sa_wins_feas = int(np.sum(diffs < 0.0))
            else:
                mean_d, lo_d, hi_d, sa_wins_feas = None, None, None, 0
            so_contrasts.append({
                "prob_key": p,
                "contrast": f"SA-HEOA minus {base_alg} (rel_gap_pct)",
                "n_seeds": len(SEEDS_20),
                "n_both_feasible": len(paired_seeds),
                "sa_feasible": sum(sa_sub[s]["is_feasible"] for s in SEEDS_20),
                "baseline_feasible": sum(b_sub[s]["is_feasible"] for s in SEEDS_20),
                "mean_diff_rel_gap_pct": mean_d,
                "ci95_rel_gap_pct": [lo_d, hi_d] if mean_d is not None else None,
                "sa_wins_all_seeds_deb": sa_wins_all,
                "sa_wins_on_both_feasible": sa_wins_feas,
                "wilcoxon_method": wilcox_method,
                "p_raw": raw_p,
            })

    adj_so = holm_adjust([c["p_raw"] for c in so_contrasts])
    for c, pa in zip(so_contrasts, adj_so):
        c["p_holm"] = pa

    # 2. Handler paired tests (1500 evals, 20 seeds) WITH strict is_feasible verification & Deb Wilcoxon
    handler_summary: Dict[str, Any] = {}
    handler_contrasts: List[Dict[str, Any]] = []
    for p in SO_PROBLEMS:
        handler_summary[p] = {}
        by_h: Dict[str, List[Dict[str, Any]]] = {}
        for h in ("deb", "epsilon", "penalty"):
            sub = sorted([r for r in handler_rows if r["prob_key"] == p and r["handler"] == h], key=lambda r: r["seed"])
            by_h[h] = sub
            feas = [r for r in sub if r["is_feasible"]]
            gaps = [r["rel_gap_pct"] for r in feas]
            handler_summary[p][h] = {
                "n_seeds": len(sub),
                "n_feasible": len(feas),
                "feasibility_pct": 100.0 * len(feas) / len(sub),
                "median_rel_gap_pct": float(np.median(gaps)) if feas else None,
                "mean_rel_gap_pct": float(np.mean(gaps)) if feas else None,
                "sd_rel_gap_pct": float(np.std(gaps, ddof=1)) if len(feas) > 1 else 0.0,
                "per_seed_rel_gap_pct": [r["rel_gap_pct"] if r["is_feasible"] else None for r in sub],
                "per_seed_cv": [r["cv_best"] for r in sub],
            }
        for h1, h2 in (("epsilon", "deb"), ("penalty", "deb"), ("epsilon", "penalty")):
            r1, r2 = by_h[h1], by_h[h2]
            raw_p, w_method, h1_wins_deb = _deb_lexicographic_wilcoxon(r1, r2)
            both_feas = [(a, b) for a, b in zip(r1, r2) if a["is_feasible"] and b["is_feasible"]]
            if both_feas:
                g1 = np.array([a["rel_gap_pct"] for a, _ in both_feas], dtype=np.float64)
                g2 = np.array([b["rel_gap_pct"] for _, b in both_feas], dtype=np.float64)
                md, lo, hi = paired_bootstrap_ci(g1 - g2, n_boot=10000, seed=BOOTSTRAP_SEED)
            else:
                md, lo, hi = None, None, None
            handler_contrasts.append({
                "prob_key": p,
                "contrast": f"{h1} minus {h2}",
                "n_seeds": len(r1),
                "n_both_feasible": len(both_feas),
                "h1_feasible": sum(a["is_feasible"] for a in r1),
                "h2_feasible": sum(b["is_feasible"] for b in r2),
                "h1_wins_all_seeds_deb": h1_wins_deb,
                "mean_diff_rel_gap_pct": md,
                "ci95_rel_gap_pct": [lo, hi] if md is not None else None,
                "wilcoxon_method": w_method,
                "p_raw": raw_p,
            })
    for c, pa in zip(handler_contrasts, holm_adjust([x["p_raw"] for x in handler_contrasts])):
        c["p_holm"] = pa

    # 3. MOO 220-eval component ablation + Holm adjustment (7 meaningful contrasts; unconstrained beta_g excluded)
    moo_summary: Dict[str, Any] = {}
    moo_contrasts: List[Dict[str, Any]] = []
    for p in moo_probs:
        moo_summary[p] = {}
        by_v: Dict[str, List[Dict[str, Any]]] = {}
        for v in moo_variants_by_prob[p]:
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
        full_hv = np.array([r["hv_ratio_pct"] for r in by_v["SA_full"]], dtype=np.float64)
        for other in moo_variants_by_prob[p]:
            if other == "SA_full":
                continue
            oth_hv = np.array([r["hv_ratio_pct"] for r in by_v[other]], dtype=np.float64)
            diffs = full_hv - oth_hv
            md, lo, hi = paired_bootstrap_ci(diffs, n_boot=10000, seed=BOOTSTRAP_SEED)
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

    # 4. Holm-adjusted Wilcoxon tests on the 4 held-out small_budget_tuning problems (unified bootstrap seed)
    heldout_tests: List[Dict[str, Any]] = []
    test_runs = tuning_json["test_runs"]
    for p in ("aop_ozonation", "zdt1", "zdt3", "shifted_rotated_zdt1"):
        sa_r = sorted([r for r in test_runs if r["problem"] == p and r["algorithm"] == "SA-NSGA-II"], key=lambda r: r["seed"])
        ns_t = sorted([r for r in test_runs if r["problem"] == p and r["algorithm"] == "NSGA-II" and r["configuration"] == "tuned"], key=lambda r: r["seed"])
        mo_t = sorted([r for r in test_runs if r["problem"] == p and r["algorithm"] == "MOEA/D" and r["configuration"] == "tuned"], key=lambda r: r["seed"])
        best_name, best_rows = (
            ("MOEA/D tuned", mo_t)
            if np.mean([r["hv_ratio_pct"] for r in mo_t]) >= np.mean([r["hv_ratio_pct"] for r in ns_t])
            else ("NSGA-II tuned", ns_t)
        )
        a_hv = np.array([r["hv_ratio_pct"] for r in sa_r], dtype=np.float64)
        b_hv = np.array([r["hv_ratio_pct"] for r in best_rows], dtype=np.float64)
        md, lo, hi = paired_bootstrap_ci(a_hv - b_hv, n_boot=10000, seed=BOOTSTRAP_SEED)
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
        "so_dev_seeds": SO_DEV_SEEDS,
        "handler_seeds": HANDLER_SEEDS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "reference_front_points": REF_FRONT_POINTS,
        "holm_family_sizes": {
            "so_matched_160_contrasts": len(so_contrasts),
            "handler_1500_contrasts": len(handler_contrasts),
            "moo_220_component_contrasts": len(moo_contrasts),
            "heldout_small_budget_holm_tests": len(heldout_tests),
        },
        "so_dev_tuned_pop_sizes": so_tuned_pop,
        "so_dev_tuning_scores": so_dev_scores,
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
        md_s = f"{c['mean_diff_rel_gap_pct']:+.3f}%" if c["mean_diff_rel_gap_pct"] is not None else "N/A"
        print(
            f"  SO {c['prob_key']} | {c['contrast']}: {md_s} "
            f"| feas {c['sa_feasible']}/{c['baseline_feasible']} | method={c['wilcoxon_method']} | Holm p={c['p_holm']:.4g}"
        )
    for c in moo_contrasts:
        print(
            f"  MOO {c['prob_key']} | {c['contrast']}: {c['mean_delta_pp']:+.2f} pp "
            f"[{c['ci95_pp'][0]:+.2f}, {c['ci95_pp'][1]:+.2f}] | Holm p={c['p_holm']:.4g}"
        )


if __name__ == "__main__":
    main()
