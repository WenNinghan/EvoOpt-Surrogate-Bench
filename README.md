# EvoOpt-Surrogate-Bench

Surrogate-assisted evolutionary search trades model-fitting overhead for fewer simulator calls. Whether that trade-off improves design quality or total runtime depends on evaluation budget, problem dimensionality, baseline population tuning, and simulator cost. This repository compares Gaussian-process and deep-ensemble infill against direct evolutionary optimizers (`HEOA`, `DE`, `PSO`, `NSGA-II`, and `MOEA/D`) across three constrained structural benchmarks, three ZDT variants, and a four-variable peroxone ($`\mathrm{O_3/H_2O_2}`$) water-treatment model.

## 1. Optimization methods and infill formulations

1. **Rank-stratified population search (`HEOA`, `evoopt/optimizers.py`)**: Following Lian et al. (2024), initial candidates are drawn from logistic-map iterates $`z_{k+1,d} = 4 z_{k,d}(1 - z_{k,d})`$. Early iterations ($`t / T_{\max} \le \rho_{\mathrm{exp}}`$) combine contraction toward the incumbent $`\mathbf{x}_{\mathrm{best}}`$ with Mantegna Lévy steps ($`\beta = 1.5`$); later iterations partition the feasibility-ranked population into four update strata (top 20%, next 30%, next 30%, bottom 20%).
2. **Constraint handling (`evoopt/constraints.py`)**: For $`\min_{\mathbf{x}} f(\mathbf{x})`$ subject to $`g_j(\mathbf{x}) \le 0`$ with total violation $`\mathrm{CV}(\mathbf{x}) = \sum_{j=1}^m \max(0, g_j(\mathbf{x}))`$, three handlers are implemented: Deb's parameter-free feasibility dominance (Deb, 2000), annealed $`\epsilon`$-constraint relaxation (Takahama & Sakai, 2006), and IQR-scaled adaptive penalties.
3. **Surrogate infill (`evoopt/surrogate.py`)**: `GaussianProcessSurrogate` fits ARD Matérn 5/2 Kriging models via concentrated log-likelihood (`L-BFGS-B`); `DeepEnsembleSurrogate` trains $`M = 5`$ SiLU multilayer perceptrons in PyTorch. For single-objective search (`SA-HEOA`), global constrained expected improvement $`\mathrm{CEI}(\mathbf{x}) = \mathrm{EI}(\mathbf{x})\prod_{j=1}^m \Phi(-\hat{\mu}_{g_j}/\hat{\sigma}_{g_j})`$ is paired with local trust-region refinement. For multi-objective search (`SA-NSGA-II`), inner `NSGA-II` searches lower-confidence-bound objectives and uncertainty-inflated constraints:

```math
\tilde{f}_k(\mathbf{x}) = \hat{\mu}_{f_k}(\mathbf{x}) - \kappa(t)\,\hat{\sigma}_{f_k}(\mathbf{x}), \qquad \tilde{g}_j(\mathbf{x}) = \hat{\mu}_{g_j}(\mathbf{x}) + \beta_g(t)\,\hat{\sigma}_{g_j}(\mathbf{x}) \le 0.
```

---

## 2. Constrained structural benchmarks: matched budgets, wall-clock cost, and constraint handlers

Table 1 compares `SA-HEOA` (`160` simulator evaluations) against both budget-matched small-population direct optimizers (`160` evaluations, `pop_size = 16`, `results/matched_controls.json`, seeds `1000–1019`) and larger-budget direct runs (`1,500` evaluations, `pop_size = 50`, `results/engineering_opt_benchmark.json`). Two-sided paired Wilcoxon signed-rank *p*-values are Holm-adjusted across the nine 160-evaluation comparisons.

| Problem ($`f^*`$) | Optimizer | Evals | Feasible | Median $`f`$ | Median gap | Mean wall time | Holm *p* vs. `SA-HEOA` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Three-Bar Truss ($`263.8958`$, $`D=2`$) | `SA-HEOA` (GP) | 160 | 100% | 263.8963 | 0.0002% | 1.58 s | — |
|  | `HEOA` (`pop=16`) | 160 | 100% | 264.5635 | 0.2530% | 0.011 s | $`1.7 \times 10^{-5}`$ |
|  | `DE` (`pop=16`) | 160 | 100% | 265.0184 | 0.4254% | 0.015 s | $`1.7 \times 10^{-5}`$ |
|  | `PSO` (`pop=16`) | 160 | 100% | 264.6471 | 0.2847% | 0.005 s | $`1.7 \times 10^{-5}`$ |
|  | `SA-HEOA-DEns` | 180 | 100% | 264.1170 | 0.0838% | — | — |
|  | `DE` (`pop=50`) | 1,500 | 100% | 263.8997 | 0.0014% | — | — |
| Spring Design ($`0.012665`$, $`D=3`$) | `SA-HEOA` (GP) | 160 | 100% | 0.013105 | 3.47% | 2.48 s | — |
|  | `HEOA` (`pop=16`) | 160 | 95% | 0.024579 | 94.07% | 0.011 s | $`1.9 \times 10^{-5}`$ |
|  | `DE` (`pop=16`) | 160 | 100% | 0.029456 | 132.58% | 0.016 s | $`1.7 \times 10^{-5}`$ |
|  | `SA-HEOA-DEns` | 180 | 95% | 0.019285 | 52.27% | — | — |
|  | `HEOA` (`pop=50`) | 1,500 | 100% | 0.013037 | 2.93% | — | — |
| Pressure Vessel ($`5885.33`$, $`D=4`$) | `SA-HEOA` (GP) | 160 | 100% | 6129.44 | 4.15% | 2.42 s | — |
|  | `PSO` (`pop=16`) | 160 | 100% | 11355.58 | 92.95% | 0.006 s | $`1.7 \times 10^{-5}`$ |
|  | `DE` (`pop=16`) | 160 | 100% | 15159.65 | 157.59% | 0.015 s | $`1.7 \times 10^{-5}`$ |
|  | `SA-HEOA-DEns` | 180 | 100% | 7026.12 | 19.38% | — | — |
|  | `HEOA` (`pop=50`) | 1,500 | 100% | 6243.69 | 6.09% | — | — |

Three trade-offs stand out. First, at 160 evaluations `SA-HEOA` substantially lowers objective error on the 3-D spring and continuous 4-D pressure-vessel problems (`3.47%` and `4.15%` median gap vs. `92.95–229.90%` for direct search, all Holm-adjusted $`p \le 1.9 \times 10^{-5}`$), whereas on the 2-D truss problem `HEOA`, `DE`, and `PSO` already get within `0.25–0.43%` of $`f^*`$. Second, GP Cholesky fitting and inner acquisition search take `1.58–2.48 s` per 160-evaluation run compared with `0.005–0.016 s` for direct algebraic evaluation; surrogate infill therefore reduces total wall-clock time only when each simulator query costs tens of milliseconds or more. Third, the five-member neural ensemble (`SA-HEOA-DEns`, `180` evaluations) trails GP Kriging across all three low-dimensional benchmarks (`52.27%` median gap on the spring problem).

![Three-bar truss search landscape and matched 160-evaluation structural controls](assets/three_bar_truss_landscape_and_trajectory.png)

![Convergence trajectories across fixed evaluation budgets](assets/surrogate_efficiency_convergence.png)

Across 20 paired seeds at 1,500 evaluations, **none** of the nine pairwise contrasts among Deb's feasibility rules, $`\epsilon`$-constraint relaxation, and adaptive penalties survived Holm adjustment (smallest Holm-adjusted $`p = 0.44`$, eight of nine $`p = 1.00`$). Apparent differences in sample medians on the spring (`1.34%` to `3.09%`) and vessel (`4.89%` to `6.09%`) benchmarks fall well within seed-to-seed variance.

![Constraint-handling comparison and null paired contrasts](assets/constraint_handling_ablation.png)

---

## 3. Multi-objective small-budget tuning and component ablation (`220` evaluations)

`evoopt.problems.AOPOzonationKineticsMOO` models contaminant residual $`1 - \eta = C_t/C_0`$, electrical and oxidant energy per order $`\mathrm{EE/O}`$, and effluent bromate ($`[\mathrm{BrO_3^-}] \le 10\;\mu\mathrm{g\,L^{-1}}`$) over four reactor variables ($`\mathrm{pH}`$, $`[\mathrm{O_3}]_0`$, $`r_{\mathrm{H_2O_2/O_3}}`$, residence time). Applying this analytical surrogate kinetic model to an actual water matrix requires experimental calibration. When evaluation budgets are unconstrained (`2,400` evaluations), direct `MOEA/D` achieves higher mean hypervolume ratio (**98.79%**) and lower IGD (**0.0041**) than 220-evaluation `SA-NSGA-II` (**98.23%**, IGD **0.0065**).

To prevent small-budget comparisons (`220` evaluations) from penalizing `NSGA-II` and `MOEA/D` for using a large default population (`pop_size = 80`), `scripts/tune_small_budget.py` tuned both direct algorithms over 13 population and operator configurations on eight development seeds (`100–107`) before freezing them on 20 held-out seeds (`1000–1019`, `results/small_budget_tuning.json`).

| Problem (`220` evaluations, `20` held-out seeds) | `NSGA-II` default → tuned | `MOEA/D` default → tuned | `SA-NSGA-II` (fixed) | Gain over stronger tuned baseline (95% CI) | Holm *p* |
| --- | ---: | ---: | ---: | ---: | ---: |
| Simulated AOP ($`D=4`$, 3 constraints) | 90.22% → 91.86% | 88.77% → 93.00% | 98.37% | +5.37 pp [4.32, 6.44] | $`8.0 \times 10^{-6}`$ |
| ZDT1 ($`D=8`$, boundary optimum) | 0.36% → 30.71% | 1.16% → 16.34% | 98.48% | +67.77 pp [59.91, 75.88] | $`8.0 \times 10^{-6}`$ |
| ZDT3 ($`D=8`$, disconnected front) | 5.33% → 36.81% | 4.68% → 33.52% | 90.65% | +53.84 pp [47.69, 60.35] | $`8.0 \times 10^{-6}`$ |
| Shifted–Rotated ZDT1 ($`D=8`$, interior) | 0.00% → 40.73% | 0.00% → 39.75% | 80.55% | +39.81 pp [34.81, 45.01] | $`8.0 \times 10^{-6}`$ |

![Held-out 220-evaluation comparison before and after direct-optimizer tuning](assets/small_budget_tuning.png)

Decomposing `SA-NSGA-II` on the same 20 held-out seeds (`scripts/run_matched_controls.py`) isolates how much of the 220-evaluation gain comes from the Gaussian-process mean versus the epistemic exploration terms $`\kappa(t)`$ and $`\beta_g(t)`$:

| Variant (`220` evaluations, `20` seeds) | AOP HV ratio | AOP wall time | AOP diff. vs. full (Holm *p*) | Rotated ZDT1 HV ratio | Rotated ZDT1 diff. vs. full (Holm *p*) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `SA-NSGA-II` (full: $`\kappa \gt 0, \beta_g \neq 0`$) | 98.37% | 2.53 s | — | 80.55% | — |
| `SA-NSGA-II` (no constraint margin, $`\beta_g = 0`$) | 98.32% | 1.89 s | +0.06 pp ($`p = 1.00`$) | 80.55% | +0.00 pp ($`p = 1.00`$) |
| `SA-NSGA-II` (GP posterior mean, $`\kappa = 0, \beta_g = 0`$) | 97.99% | 1.57 s | +0.38 pp ($`p = 8.4 \times 10^{-4}`$) | 78.90% | +1.65 pp ($`p = 0.57`$) |
| Stronger tuned direct optimizer (`MOEA/D` / `NSGA-II`) | 93.00% | 0.041 s | +5.37 pp ($`p = 1.5 \times 10^{-5}`$) | 40.73% | +39.81 pp ($`p = 1.5 \times 10^{-5}`$) |

Fitting the Gaussian-process posterior mean (`kappa = 0, beta_g = 0`) already accounts for `93%` of the hypervolume gain over tuned `MOEA/D` on the AOP model (`97.99%` vs. `93.00%`) and `96%` of the gain over tuned `NSGA-II` on shifted–rotated ZDT1 (`78.90%` vs. `40.73%`), while incurring `1.57–5.23 s` of surrogate overhead versus `0.02–0.06 s` for direct search. Adding objective LCB exploration ($`\kappa \gt 0`$) provides a small statistically significant improvement on AOP (`+0.38 pp`, 95% CI `0.22–0.56`, Holm-adjusted $`p = 8.4 \times 10^{-4}`$) and a non-significant `+1.65 pp` (`-0.22` to `+3.65`, Holm-adjusted $`p = 0.57`$) on shifted–rotated ZDT1; the constraint margin $`\beta_g(t)`$ has negligible effect (`+0.06 pp`, Holm-adjusted $`p = 1.00`$).

![Simulated AOP Pareto front and 220-evaluation component ablation](assets/pareto_frontier_chemical_and_zdt.png)

---

## 4. Reproducibility

```bash
pip install -e ".[dev]"
pytest -q

# Re-run 20-seed structural & MOO benchmarks, small-budget tuning, and matched controls
python scripts/run_benchmarks.py
python scripts/tune_small_budget.py
python scripts/run_matched_controls.py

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
