"""Select small-budget direct optimizers on development seeds, then test frozen configurations."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import os
from pathlib import Path
import platform
import sys
import warnings

if sys.platform == "win32" and hasattr(platform, "_wmi"):
    # Avoid Windows WMI serialization hangs in spawned multiprocessing workers
    platform._wmi = None

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
from threadpoolctl import threadpool_limits
import torch

torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import evoopt as eo
from evoopt.editorial_style import paired_bootstrap_ci


BUDGET = 220
PROBLEMS = ("aop_ozonation", "zdt1", "zdt3", "shifted_rotated_zdt1")
BASELINES = ("NSGA-II", "MOEA/D")
TUNING_SEEDS = tuple(range(100, 108))
TEST_SEEDS = tuple(range(1000, 1020))
SA_CONFIG = {"n_init": 40, "infill_per_iter": 12, "inner_pop_size": 52, "inner_max_evals": 728}
REF_FRONT_POINTS = 1000
BOOTSTRAP_SEED = 2026


def candidates(algorithm: str):
    options = [{"pop_size": 80}]  # Original benchmark, also eligible for selection.
    for pop in (10, 20, 40):
        for eta_m in (5, 20):
            if algorithm == "NSGA-II":
                options.extend({"pop_size": pop, "eta_m": eta_m, "eta_c": eta_c} for eta_c in (5, 20))
            else:
                options.extend(
                    {"pop_size": pop, "eta_m": eta_m, "n_neighbors": max(3, int(frac * pop))}
                    for frac in (0.25, 0.75)
                )
    return options


@lru_cache(maxsize=None)
def reference(problem_key: str):
    return eo.reference_front_and_hv(problem_key, n_points=REF_FRONT_POINTS)


def run(job):
    problem_key, algorithm, config, seed = job
    problem = eo.build_moo_benchmark(problem_key)
    front_ref, hv_ref = reference(problem_key)
    optimizer = {"NSGA-II": eo.NSGA2, "MOEA/D": eo.MOEAD, "SA-NSGA-II": eo.SurrogateAssistedNSGA2}[algorithm]
    result = optimizer(max_evals=BUDGET, seed=seed, **config).optimize(problem, track_hv=False)
    if result.n_evals != BUDGET or len(result.evaluated_X) != BUDGET:
        raise RuntimeError(f"Evaluation archive does not match budget for {job}")
    feasible = eo.compute_cv(result.G_pareto) <= 0.0
    front = result.F_pareto[feasible]
    hv = eo.compute_hypervolume(front, problem.ref_point)
    record = {
        "problem": problem_key,
        "algorithm": algorithm,
        "parameters": config,
        "seed": seed,
        "n_evals": result.n_evals,
        "n_feasible_pareto": len(front),
        "hv": hv,
        "hv_ratio_pct": 100.0 * hv / hv_ref,
        "igd": eo.compute_igd(front, front_ref, normalize=False) if len(front) else None,
    }
    if seed in TEST_SEEDS:
        record["front_x"] = result.X_pareto[feasible].tolist()
        record["front_f"] = front.tolist()
    return record


def summarize(rows):
    hv = [r["hv_ratio_pct"] for r in rows]
    igd = [r["igd"] for r in rows if r["igd"] is not None]
    return {
        "n": len(rows),
        "feasible_runs": len(igd),
        "mean_hv_ratio_pct": float(np.mean(hv)),
        "sd_hv_ratio_pct": float(np.std(hv, ddof=1)),
        "mean_igd_feasible": float(np.mean(igd)) if igd else None,
    }


def paired_difference(sa, other):
    first = {r["seed"]: r["hv_ratio_pct"] for r in sa}
    second = {r["seed"]: r["hv_ratio_pct"] for r in other}
    if first.keys() != second.keys() or len(first) != len(sa) or len(second) != len(other):
        raise ValueError("Unpaired or duplicate test seeds")
    diffs = np.array([first[s] - second[s] for s in sorted(first)], dtype=np.float64)
    mean_d, lo_d, hi_d = paired_bootstrap_ci(diffs, n_boot=10000, seed=BOOTSTRAP_SEED)
    return {
        "mean_delta_pp": mean_d,
        "paired_percentile95_pp": [lo_d, hi_d],
        "sa_wins": int(np.count_nonzero(diffs > 0)),
        "ties": int(np.count_nonzero(diffs == 0)),
    }


def limit_threads() -> None:
    threadpool_limits(limits=1)
    torch.set_num_threads(1)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    cache_group = parser.add_mutually_exclusive_group()
    cache_group.add_argument(
        "--force",
        action="store_true",
        help="Recompute all tuning and held-out test runs from scratch (default behavior).",
    )
    cache_group.add_argument(
        "--resume",
        action="store_true",
        help="Reuse matching cached runs from results/small_budget_tuning.json (prints explicit cache warning).",
    )
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    grid = {a: candidates(a) for a in BASELINES}
    root = ROOT / "results"
    root.mkdir(exist_ok=True)
    path = root / "small_budget_tuning.json"

    prior_tuning = {}
    prior_test = {}
    if args.resume and path.exists():
        old_data = json.loads(path.read_text(encoding="utf-8"))
        for r in old_data.get("tuning_runs", []):
            prior_tuning[(r["problem"], r["algorithm"], json.dumps(r["parameters"], sort_keys=True), r["seed"])] = r
        for r in old_data.get("test_runs", []):
            prior_test[(r["problem"], r["algorithm"], json.dumps(r["parameters"], sort_keys=True), r["seed"])] = r
        msg = (
            f"[CACHE HIT WARNING] --resume loaded {len(prior_tuning)} cached tuning runs and "
            f"{len(prior_test)} cached test runs from {path}. "
            "Pass --force (or omit --resume) to recompute from scratch."
        )
        warnings.warn(msg, UserWarning, stacklevel=2)
        print(msg, flush=True)
    elif args.force:
        print("[tune_small_budget] --force specified: recomputing all runs from scratch.", flush=True)
    else:
        print("[tune_small_budget] Running fresh full benchmark (pass --resume to reuse cache).", flush=True)

    all_tuning_specs = [
        (p, a, cfg, seed) for p in PROBLEMS for a in BASELINES for cfg in grid[a] for seed in TUNING_SEEDS
    ]
    missing_tuning = [
        sp for sp in all_tuning_specs
        if (sp[0], sp[1], json.dumps(sp[2], sort_keys=True), sp[3]) not in prior_tuning
    ]
    selections = {}
    with ProcessPoolExecutor(max_workers=args.workers, initializer=limit_threads) as pool:
        if missing_tuning:
            for r in pool.map(run, missing_tuning, chunksize=4):
                prior_tuning[(r["problem"], r["algorithm"], json.dumps(r["parameters"], sort_keys=True), r["seed"])] = r
        tuning = [prior_tuning[(sp[0], sp[1], json.dumps(sp[2], sort_keys=True), sp[3])] for sp in all_tuning_specs]
        for problem in PROBLEMS:
            selections[problem] = {}
            for algorithm in BASELINES:
                sub = [r for r in tuning if r["problem"] == problem and r["algorithm"] == algorithm]
                scores = [summarize([r for r in sub if r["parameters"] == cfg]) for cfg in grid[algorithm]]
                # First maximum in the declared grid resolves ties, including ties with the default.
                ix = max(range(len(scores)), key=lambda i: scores[i]["mean_hv_ratio_pct"])
                selections[problem][algorithm] = {"parameters": grid[algorithm][ix], "tuning_scores_in_grid_order": scores}
        print(f"Tuning complete: {len(tuning)} runs ({len(missing_tuning)} computed). Testing frozen configurations...", flush=True)
        test_jobs = []
        labels = []
        for problem in PROBLEMS:
            for algorithm in BASELINES:
                for label, cfg in [("default", grid[algorithm][0]), ("tuned", selections[problem][algorithm]["parameters"])]:
                    test_jobs.extend((problem, algorithm, cfg, seed) for seed in TEST_SEEDS)
                    labels.extend([label] * len(TEST_SEEDS))
            test_jobs.extend((problem, "SA-NSGA-II", SA_CONFIG, seed) for seed in TEST_SEEDS)
            labels.extend(["fixed"] * len(TEST_SEEDS))
        missing_test = [
            jb for jb in test_jobs
            if (jb[0], jb[1], json.dumps(jb[2], sort_keys=True), jb[3]) not in prior_test
        ]
        if missing_test:
            for r in pool.map(run, missing_test, chunksize=1):
                prior_test[(r["problem"], r["algorithm"], json.dumps(r["parameters"], sort_keys=True), r["seed"])] = r
        test = [prior_test[(jb[0], jb[1], json.dumps(jb[2], sort_keys=True), jb[3])] for jb in test_jobs]

    for row, label in zip(test, labels):
        row["configuration"] = label
    summaries = {}
    for problem in PROBLEMS:
        groups = {}
        for row in test:
            if row["problem"] == problem:
                groups.setdefault(row["algorithm"] + " " + row["configuration"], []).append(row)
        summaries[problem] = {}
        for name, rows in groups.items():
            summary = summarize(rows)
            if name.endswith("tuned"):
                summary["sa_minus_this"] = paired_difference(groups["SA-NSGA-II fixed"], rows)
            summaries[problem][name] = summary
    payload = {
        "budget_per_run": BUDGET,
        "tuning_seeds": list(TUNING_SEEDS),
        "test_seeds": list(TEST_SEEDS),
        "reference_front_points": REF_FRONT_POINTS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "candidate_grid": grid,
        "fixed_surrogate": SA_CONFIG,
        "selection": "Maximum mean feasible-front HV ratio by problem and algorithm; empty feasible front receives zero HV; first candidate wins exact ties.",
        "reference_hv": {p: reference(p)[1] for p in PROBLEMS},
        "evaluation_costs": {"tuning": BUDGET * len(tuning), "test": BUDGET * len(test)},
        "selections": selections,
        "summaries": summaries,
        "tuning_runs": tuning,
        "test_runs": test,
    }
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)
    print(json.dumps(summaries, indent=2), flush=True)


if __name__ == "__main__":
    main()
