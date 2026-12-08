# EvoOpt-Surrogate-Bench

Surrogate-assisted evolutionary search trades model-fitting overhead for fewer simulator calls. Whether that trade-off improves design quality or total runtime depends on evaluation budget, problem dimensionality, baseline population tuning, and simulator cost. This repository compares Gaussian-process and deep-ensemble infill against direct evolutionary optimizers (`HEOA`, `DE`, `PSO`, `NSGA-II`, and `MOEA/D`) across three constrained structural benchmarks, three ZDT variants, and a four-variable peroxone ($`\mathrm{O_3/H_2O_2}`$) water-treatment model. Additional standard test problems (`WeldedBeam`, `ZDT2`, and `OSY`) are also implemented and exported via `evoopt.get_problem` / `evoopt.build_moo_benchmark` for extensibility.

## 1. Optimization methods and infill formulations

1. **Rank-stratified population search (`HEOA`, `evoopt/optimizers.py`)**: Following Lian et al. (2024), initial candidates are drawn from logistic-map iterates $`z_{k+1,d} = 4 z_{k,d}(1 - z_{k,d})`$. Early iterations ($`t / T_{\max} \le \rho_{\mathrm{exp}}`$) combine contraction toward the incumbent $`\mathbf{x}_{\mathrm{best}}`$ with Mantegna Lévy steps ($`\beta = 1.5`$); later iterations partition the feasibility-ranked population into four update strata (top 20%, next 30%, next 30%, bottom 20%).
2. **Constraint handling (`evoopt/constraints.py`)**: For $`\min_{\mathbf{x}} f(\mathbf{x})`$ subject to $`g_j(\mathbf{x}) \le 0`$ with total violation $`\mathrm{CV}(\mathbf{x}) = \sum_{j=1}^m \max(0, g_j(\mathbf{x}))`$, three handlers are implemented: Deb's parameter-free feasibility dominance (Deb, 2000), annealed $`\epsilon`$-constraint relaxation (Takahama & Sakai, 2006), and IQR-scaled adaptive penalties with per-constraint violation normalization.
3. **Surrogate infill (`evoopt/surrogate.py`)**: `GaussianProcessSurrogate` fits ARD Matérn 5/2 Kriging models via concentrated log-likelihood (`L-BFGS-B`) with adaptive jitter fallback; `DeepEnsembleSurrogate` trains $`M = 5`$ SiLU multilayer perceptrons in PyTorch using local RNG isolation and exact `fan_in` initialization. For single-objective search (`SA-HEOA`), global constrained expected improvement $`\mathrm{CEI}(\mathbf{x}) = \mathrm{EI}(\mathbf{x})\prod_{j=1}^m \Phi(-\hat{\mu}_{g_j}/\hat{\sigma}_{g_j})`$ is paired with local trust-region refinement (normalized over the union of trust-region and local training bounds) and CEI-ranked MaxMin-repelled batch infill. For multi-objective search (`SA-NSGA-II`), inner `NSGA-II` searches lower-confidence-bound objectives and non-negative uncertainty-inflated constraints ($`\beta_g(t) \in [0.10, 0.40]`$):

```math
\tilde{f}_k(\mathbf{x}) = \hat{\mu}_{f_k}(\mathbf{x}) - \kappa(t)\,\hat{\sigma}_{f_k}(\mathbf{x}), \qquad \tilde{g}_j(\mathbf{x}) = \hat{\mu}_{g_j}(\mathbf{x}) + \beta_g(t)\,\hat{\sigma}_{g_j}(\mathbf{x}) \le 0.
```

---

## 2. Constrained structural benchmarks: matched budgets, wall-clock cost, and constraint handlers

Table 1 compares `SA-HEOA` (GP) and `SA-HEOA-DEns` (PyTorch Deep Ensemble, using identical `160`-evaluation budget and infill schedule: `n_init = 24`, `infill_per_iter = 6`, `inner_pop_size = 32`, `inner_max_evals = 384`) against budget-matched direct optimizers whose population sizes were selected on eight development seeds (`100–107`, `pop_size` grid `{8, 12, 16, 20, 24, 32}`) before evaluation on 20 held-out seeds (`1000–1019`, `results/matched_controls.json`). Two-sided paired Wilcoxon signed-rank *p*-values use pooled Deb lexicographic ranks whenever any seed is infeasible (preventing survivor-bias dropping) and are Holm-adjusted across all 12 matched 160-evaluation comparisons.

| Problem ($`f^*`$) | Optimizer (`160` evals, seeds `1000–1019`) | Feasible | Median $`f`$ | Median gap | Mean wall time | Holm *p* vs. `SA-HEOA` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Three-Bar Truss ($`263.8958`$, $`D=2`$) | `SA-HEOA` (GP) | 100% | 263.8964 | 0.0002% | 1.65 s | — |
|  | `SA-HEOA-DEns` (Deep Ensemble) | 100% | 263.9040 | 0.0031% | 8.19 s | $`2.3 \times 10^{-5}`$ |
|  | `DE` (`pop=8`, tuned) | 100% | 264.0980 | 0.0766% | 0.012 s | $`2.3 \times 10^{-5}`$ |
|  | `HEOA` (`pop=12`, tuned) | 100% | 264.4499 | 0.2099% | 0.009 s | $`2.3 \times 10^{-5}`$ |
|  | `PSO` (`pop=16`, tuned) | 100% | 264.6470 | 0.2847% | 0.006 s | $`2.3 \times 10^{-5}`$ |
| Spring Design ($`0.012665`$, $`D=3`$) | `SA-HEOA` (GP) | 100% | 0.012744 | 0.62% | 1.86 s | — |
|  | `SA-HEOA-DEns` (Deep Ensemble) | 100% | 0.018438 | 45.58% | 7.47 s | $`2.0 \times 10^{-3}`$ |
|  | `DE` (`pop=12`, tuned) | 100% | 0.021319 | 68.32% | 0.014 s | $`2.3 \times 10^{-5}`$ |
|  | `HEOA` (`pop=16`, tuned) | 95% | 0.024579 | 94.07% | 0.010 s | $`2.6 \times 10^{-4}`$ |
|  | `PSO` (`pop=8`, tuned) | 100% | 0.025921 | 104.67% | 0.008 s | $`2.3 \times 10^{-5}`$ |
| Pressure Vessel ($`5885.33`$, $`D=4`$) | `SA-HEOA` (GP) | 100% | 5990.63 | 1.79% | 1.83 s | — |
|  | `SA-HEOA-DEns` (Deep Ensemble) | 100% | 6190.81 | 5.19% | 7.64 s | $`5.2 \times 10^{-4}`$ |
|  | `DE` (`pop=8`, tuned) | 100% | 10684.64 | 81.55% | 0.014 s | $`2.3 \times 10^{-5}`$ |
|  | `PSO` (`pop=20`, tuned) | 100% | 10730.60 | 82.33% | 0.005 s | $`2.3 \times 10^{-5}`$ |
|  | `HEOA` (`pop=20`, tuned) | 100% | 14966.29 | 154.30% | 0.008 s | $`2.3 \times 10^{-5}`$ |

For larger-budget reference (`1,500` evaluations, `pop_size = 50`, separate seed pool `0–19`, `results/engineering_opt_benchmark.json`, all 100% feasible), direct optimizers achieve median objective (gap): Three-Bar Truss `HEOA` `263.8993` (`0.0013%`), `DE` `263.8997` (`0.0014%`), `PSO` `263.9373` (`0.0157%`); Spring Design `HEOA` `0.013037` (`2.93%`), `DE` `0.013227` (`4.44%`), `PSO` `0.013724` (`8.36%`); Pressure Vessel `HEOA` `6243.69` (`6.09%`), `PSO` `6606.16` (`12.25%`), `DE` `6913.87` (`17.48%`).

Three trade-offs stand out. First, at 160 evaluations `SA-HEOA` substantially lowers objective error on the 3-D spring and continuous 4-D pressure-vessel problems (`0.62%` and `1.79%` median gap vs. `68.32–154.30%` for dev-tuned direct search, all Holm-adjusted $`p \le 2.6 \times 10^{-4}`$), whereas on the 2-D truss problem tuned direct `DE`, `HEOA`, and `PSO` already reach within `0.08–0.28%` of $`f^*`$. Second, GP Cholesky fitting and inner acquisition search take `1.65–1.86 s` per 160-evaluation run (`7.47–8.19 s` for the five-member PyTorch Deep Ensemble) compared with `0.005–0.014 s` for direct algebraic evaluation; surrogate infill therefore reduces total wall-clock time only when each simulator query costs tens of milliseconds or more. Third, under an identical 160-evaluation schedule on the held-out seed pool (`1000–1019`), `SA-HEOA-DEns` reaches `0.0031%` median gap on the truss and `5.19%` on the pressure vessel (versus `7.03%` on the separate `0–19` pool in `results/engineering_opt_benchmark.json`, where 1,500-evaluation `HEOA` reaches `6.09%`), yet still trails GP Kriging across all three low-dimensional benchmarks (Holm-adjusted $`p \le 2.0 \times 10^{-3}`$, `45.58%` median gap on the spring problem).

![Three-bar truss search landscape and matched 160-evaluation structural controls](assets/three_bar_truss_landscape_and_trajectory.png)

![Convergence trajectories across fixed evaluation budgets](assets/surrogate_efficiency_convergence.png)

Across 20 paired seeds (`0–19`, all 100% feasible) at 1,500 evaluations, **none** of the nine pairwise contrasts among Deb's feasibility rules, normalized $`\epsilon`$-constraint relaxation, and normalized adaptive penalties survived Holm adjustment (all nine Holm-adjusted $`p = 1.00`$, smallest raw $`p = 0.165`$). Apparent differences in sample medians on the truss (`0.0010%` to `0.0055%`), spring (`2.61%` to `5.52%`), and vessel (`4.92%` to `6.09%`) benchmarks fall well within seed-to-seed variance.

![Constraint-handling comparison and null paired contrasts](assets/constraint_handling_ablation.png)

---

## 3. Multi-objective small-budget tuning and component ablation (`220` evaluations)

`evoopt.problems.AOPOzonationKineticsMOO` models contaminant residual $`1 - \eta = C_t/C_0`$, electrical and oxidant energy per order $`\mathrm{EE/O}`$, and effluent bromate ($`[\mathrm{BrO_3^-}] \le 10\;\mu\mathrm{g\,L^{-1}}`$) over four reactor variables ($`\mathrm{pH}`$, $`[\mathrm{O_3}]_0`$, $`r_{\mathrm{H_2O_2/O_3}}`$, residence time). Applying this analytical surrogate kinetic model to an actual water matrix requires experimental calibration. Reference hypervolumes use exact analytical values for `ZDT1` / `ShiftedRotatedZDT1` (`0.876667`), a 4,000-point exact front for `ZDT3` (`1.331702`), and an SLSQP-refined feasible reference front without chord interpolation for AOP (`0.093081`). When evaluation budgets are unconstrained (`2,400` evaluations, seeds `0–19`, `results/pareto_metrics.csv`), direct `MOEA/D` achieves higher mean hypervolume ratio (**98.43%**) and lower IGD (**0.0063**) than 220-evaluation `SA-NSGA-II` (**98.07%**, IGD **0.0093**).

To prevent small-budget comparisons (`220` evaluations) from penalizing `NSGA-II` and `MOEA/D` for using a large default population (`pop_size = 80`), `scripts/tune_small_budget.py` tuned both direct algorithms over 13 population and operator configurations on eight development seeds (`100–107`) before freezing them on 20 held-out seeds (`1000–1019`, `results/small_budget_tuning.json`). Table 2 reports Holm-adjusted Wilcoxon *p*-values across the four held-out benchmark problems ($`m = 4`$, giving $`4 \times 2^{-19} = 7.6 \times 10^{-6}`$ for 20/20 wins).

| Problem (`220` evaluations, `20` held-out seeds) | `NSGA-II` default → tuned | `MOEA/D` default → tuned | `SA-NSGA-II` (fixed) | Gain over stronger tuned baseline (95% CI) | Holm *p* ($`m=4`$) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Simulated AOP ($`D=4`$, 3 constraints) | 89.01% → 91.73% | 89.26% → 91.50% | 98.15% | +6.42 pp [5.21, 7.76] | $`7.6 \times 10^{-6}`$ |
| ZDT1 ($`D=8`$, boundary optimum) | 0.46% → 37.99% | 0.50% → 20.18% | 98.27% | +60.28 pp [51.95, 69.03] | $`7.6 \times 10^{-6}`$ |
| ZDT3 ($`D=8`$, disconnected front) | 4.57% → 39.23% | 3.39% → 19.63% | 92.83% | +53.59 pp [46.60, 60.76] | $`7.6 \times 10^{-6}`$ |
| Shifted–Rotated ZDT1 ($`D=8`$, interior) | 15.75% → 40.23% | 12.11% → 35.52% | 79.61% | +39.38 pp [34.14, 44.88] | $`7.6 \times 10^{-6}`$ |

![Held-out 220-evaluation comparison before and after direct-optimizer tuning](assets/small_budget_tuning.png)

Decomposing `SA-NSGA-II` on the same 20 held-out seeds (`scripts/run_matched_controls.py`) isolates how much of the 220-evaluation gain comes from the Gaussian-process mean versus the epistemic exploration terms $`\kappa(t)`$ and non-negative $`\beta_g(t)`$. The tautological $`\beta_g = 0`$ ablation on unconstrained `Shifted–Rotated ZDT1` (`n_constraints = 0`) is excluded, yielding a seven-contrast Holm family ($`m = 7`$, giving $`7 \times 2^{-19} = 1.3 \times 10^{-5}`$ for 20/20 wins):

| Variant (`220` evaluations, `20` seeds) | AOP HV ratio | AOP wall time | AOP diff. vs. full (Holm *p*, $`m=7`$) | Rotated ZDT1 HV ratio | Rotated ZDT1 diff. vs. full (Holm *p*, $`m=7`$) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `SA-NSGA-II` (full: $`\kappa > 0, \beta_g \ge 0`$) | 98.15% | 3.80 s | — | 79.61% | — |
| `SA-NSGA-II` (no constraint margin, $`\beta_g = 0`$) | 98.23% | 4.18 s | -0.08 pp ($`p = 1.00`$) | N/A (unconstrained) | N/A (unconstrained) |
| `SA-NSGA-II` (GP posterior mean, $`\kappa = 0, \beta_g = 0`$) | 97.58% | 4.55 s | +0.57 pp ($`p = 0.017`$) | 78.92% | +0.69 pp ($`p = 1.00`$) |
| Stronger tuned direct optimizer (`NSGA-II`) | 91.73% | 0.034 s | +6.42 pp ($`p = 1.3 \times 10^{-5}`$) | 40.23% | +39.38 pp ($`p = 1.3 \times 10^{-5}`$) |

Fitting the Gaussian-process posterior mean (`kappa = 0, beta_g = 0`) already accounts for `91%` of the hypervolume gain over tuned `NSGA-II` on the AOP model (`97.58%` vs. `91.73%`) and `98%` of the gain over tuned `NSGA-II` on shifted–rotated ZDT1 (`78.92%` vs. `40.23%`), while incurring `3.80–9.66 s` of surrogate overhead versus `0.03–0.06 s` (`0.034–0.057 s`) for direct search. Adding objective LCB exploration ($`\kappa > 0`$) provides a small statistically significant improvement on AOP (`+0.57 pp`, 95% CI `0.25–0.90`, Holm-adjusted $`p = 0.017`$) and a non-significant `+0.69 pp` (`-1.52` to `+3.05`, Holm-adjusted $`p = 1.00`$) on shifted–rotated ZDT1; the positive conservative constraint margin $`\beta_g(t) \in [0.10, 0.40]`$ incurs no statistically significant hypervolume penalty (`-0.08 pp`, 95% CI `-0.44` to `+0.28`, Holm-adjusted $`p = 1.00`$) while maintaining 100% regulatory feasibility.

![Simulated AOP Pareto front and 220-evaluation component ablation](assets/pareto_frontier_chemical_and_zdt.png)

---

## 4. Reproducibility

Set single-thread BLAS variables (`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`) for bit-exact reproducibility of GP Cholesky factorizations and PyTorch ensemble updates across runs:

```bash
pip install -e ".[dev]"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -q

# Re-run 20-seed structural & MOO benchmarks, small-budget tuning (--force is default; --resume reuses cache with warning), and matched controls
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/run_benchmarks.py
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/tune_small_budget.py --force
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/run_matched_controls.py

# Regenerate all five 600-DPI figures with programmatic QA checks
python scripts/generate_figures.py
```

## References

1. Deb, K. (2000). An efficient constraint handling method for genetic algorithms. *Computer Methods in Applied Mechanics and Engineering*, 186(2–4), 311–338.
2. Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70.
3. Jones, D. R., Schonlau, M., & Welch, W. J. (1998). Efficient global optimization of expensive black-box functions. *Journal of Global Optimization*, 13(4), 455–492.
4. Lian, J., Hui, G., Ma, L., et al. (2024). Human evolutionary optimization algorithm. *Expert Systems with Applications*, 241, 122638.
5. Takahama, T., & Sakai, S. (2006). Constrained optimization by the $`\epsilon`$ constrained differential evolution with gradient-based mutation and feasible elites. *IEEE Congress on Evolutionary Computation*, 1–8.

## License

MIT License (`LICENSE`).
