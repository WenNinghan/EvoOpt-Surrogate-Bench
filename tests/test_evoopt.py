"""
Comprehensive Unit & Integration Test Suite for EvoOpt-Surrogate-Bench.

Verifies:
  1. Engineering & AOP reaction benchmark formulations and analytical global optima
  2. Deb's Feasibility Rules, Adaptive Penalty, and Epsilon-Constraint dominance
  3. Constrained non-dominated sorting, crowding distance, exact Hypervolume, IGD, Knee-Point
  4. HEOA, DE, and PSO convergence on constrained structural design benchmarks
  5. Kriging (GP) & PyTorch Deep Ensemble surrogates, CEI = EI * PoF infill criteria,
     and strict evaluation budget adherence of SA-HEOA and SA-NSGA-II
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import evoopt as eo


# ==============================================================================
# 1. Benchmark Formulations & Analytical Optima
# ==============================================================================


def test_three_bar_truss_analytical_optimum():
    prob = eo.ThreeBarTruss()
    f_val, g_val = prob.evaluate(prob.x_opt)
    assert np.isclose(f_val, 263.895843376, atol=1e-6)
    assert np.all(g_val <= 1e-9), f"Expected feasible x_opt, got g={g_val}"
    # Active stress constraint g_1(x*) == 0
    assert np.isclose(g_val[0], 0.0, atol=1e-8)


def test_spring_vessel_and_welded_beam_optima():
    spring = eo.TensionCompressionSpring()
    f_s, g_s = spring.evaluate(spring.x_opt)
    assert np.isclose(f_s, 0.0126652328, atol=1e-8)
    assert np.all(g_s <= 0.0), f"Spring x_opt must be strictly feasible, got g={g_s}"
    assert eo.compute_cv(g_s) == 0.0

    vessel_cont = eo.PressureVessel(discrete_thickness=False)
    f_vc, g_vc = vessel_cont.evaluate(vessel_cont.x_opt)
    assert np.isclose(f_vc, 5885.3327736, atol=1e-6)
    assert np.all(g_vc <= 0.0)
    assert eo.compute_cv(g_vc) == 0.0

    vessel_disc = eo.PressureVessel(discrete_thickness=True)
    f_vd, g_vd = vessel_disc.evaluate(vessel_disc.x_opt)
    assert np.isclose(f_vd, 6059.71433505, atol=1e-6)
    assert np.isclose(f_vd, vessel_disc.f_opt, atol=1e-10)
    assert np.all(g_vd <= 0.0)
    assert eo.compute_cv(g_vd) == 0.0

    beam = eo.WeldedBeam()
    f_b, g_b = beam.evaluate(beam.x_opt)
    assert np.isclose(f_b, 1.7248523086, atol=1e-8)
    assert np.all(g_b <= 0.0)
    assert eo.compute_cv(g_b) == 0.0


def test_aop_ozonation_kinetics_and_bromate_constraint():
    aop = eo.AOPOzonationKineticsMOO()
    # High O3 without H2O2 at alkaline pH should trigger bromate > 10 ug/L (g1 > 0)
    x_unsafe = np.array([8.6, 10.5, 0.0, 20.0])
    f_u, g_u = aop.evaluate(x_unsafe)
    diag_u = aop.evaluate_diagnostics(x_unsafe)
    assert diag_u["bromate_ug_L"] > 10.0
    assert g_u[0] > 0.0

    # Excess H2O2 (r = 1.2 > 0.60 stoichiometric limit) at high O3 persists in effluent (g3 > 0)
    x_excess_h2o2 = np.array([8.5, 11.5, 1.2, 30.0])
    _, g_ex = aop.evaluate(x_excess_h2o2)
    diag_ex = aop.evaluate_diagnostics(x_excess_h2o2)
    assert diag_ex["h2o2_res_mg_L"] > 3.5
    assert g_ex[2] > 0.0

    # Moderate O3 with peroxone H2O2 dosing at neutral pH satisfies all constraints
    x_safe = np.array([7.2, 4.2, 0.55, 16.0])
    f_s, g_s = aop.evaluate(x_safe)
    diag_s = aop.evaluate_diagnostics(x_safe)
    assert diag_s["bromate_ug_L"] <= 10.0
    assert np.all(g_s <= 0.0)
    assert 0.65 <= diag_s["eta_removal"] < 1.0
    # Verify exact Bolton (2001) IUPAC EE/O = E_elec / log10(C0 / Ct)
    log10_removal = -np.log10(diag_s["f1_residual"])
    assert np.isclose(diag_s["eeo_kwh_m3_order"], diag_s["energy_kwh_m3"] / log10_removal, rtol=1e-10)

    pf = aop.pareto_front(n_points=60)
    assert pf.shape == (60, 2)
    assert np.all(np.diff(pf[:, 0]) > 0)
    assert np.all(np.diff(pf[:, 1]) <= 1e-8)

    # Verify OSY 5-region Deb (2002) analytical Pareto front coverage
    osy = eo.OSY()
    pf_osy = osy.pareto_front(n_points=120)
    assert pf_osy[0, 0] <= -273.5 and pf_osy[-1, 0] >= -43.0
    assert pf_osy[-1, 1] <= 4.1 and pf_osy[0, 1] >= 75.5


# ==============================================================================
# 2. Constraint-Handling Mechanisms
# ==============================================================================


def test_deb_feasibility_rules():
    deb = eo.DebFeasibilityRules()
    # Rule 1: Both feasible -> smaller objective wins
    assert deb.is_better(10.0, np.array([-0.1, -0.2]), 12.0, np.array([-0.5, -0.5]))
    assert not deb.is_better(15.0, np.array([-0.1, -0.2]), 12.0, np.array([-0.5, -0.5]))

    # Rule 2: Feasible beats infeasible even if infeasible has tiny objective
    assert deb.is_better(500.0, np.array([0.0, -0.1]), 1.0, np.array([0.05, -0.2]))
    assert not deb.is_better(1.0, np.array([0.05, -0.2]), 500.0, np.array([0.0, -0.1]))

    # Rule 3: Both infeasible -> smaller total CV wins regardless of objective
    assert deb.is_better(999.0, np.array([0.1, 0.0]), 1.0, np.array([0.2, 0.2]))

    # Population ranking check
    f_pop = np.array([1.0, 200.0, 150.0, 50.0])
    G_pop = np.array([
        [0.5, 0.5],   # CV = 1.0 (infeasible, worst)
        [-0.1, 0.0],  # CV = 0.0 (feasible, f=200)
        [-0.2, -0.1], # CV = 0.0 (feasible, f=150 -> best!)
        [0.2, 0.0],   # CV = 0.2 (infeasible, 3rd)
    ])
    ranked = deb.rank_population(f_pop, G_pop)
    assert list(ranked) == [2, 1, 3, 0]


def test_epsilon_and_penalty_handlers():
    f_init = np.array([10.0, 20.0, 30.0, 40.0])
    G_init = np.array([[0.0, -0.1], [0.2, 0.0], [0.6, 0.2], [1.2, 0.3]])

    eps_h = eo.EpsilonConstraintHandler(theta_quantile=0.5, cp=3.0, cutoff_ratio=0.6)
    eps_h.initialize(f_init, G_init)
    assert eps_h.epsilon_level(0.0) > 0.0
    assert eps_h.epsilon_level(0.7) == 0.0  # Strictly zero after cutoff_ratio

    pen_h = eo.AdaptivePenaltyConstraintHandler()
    pen_h.initialize(f_init, G_init)
    pen_early = pen_h.penalized_objective(f_init, G_init, progress=0.1)
    pen_late = pen_h.penalized_objective(f_init, G_init, progress=0.9)
    # Infeasible solutions incur strictly higher penalty at late generations
    assert pen_late[3] > pen_early[3]
    assert np.isclose(pen_late[0], pen_early[0])


# ==============================================================================
# 3. Non-Dominated Sorting, Hypervolume, IGD, and Knee-Point
# ==============================================================================


def test_fast_non_dominated_sort_and_crowding():
    F = np.array([
        [0.1, 0.9],  # Front 0 (feasible)
        [0.5, 0.5],  # Front 0 (feasible)
        [0.9, 0.1],  # Front 0 (feasible)
        [0.6, 0.7],  # Front 1 (dominated by [0.5, 0.5])
        [0.0, 0.0],  # Infeasible -> pushed to last front despite utopia objective!
    ])
    G = np.array([
        [-1.0],
        [-0.5],
        [0.0],
        [-0.2],
        [0.4],
    ])
    fronts = eo.fast_non_dominated_sort(F, G)
    assert set(fronts[0]) == {0, 1, 2}
    assert fronts[1] == [3]
    assert fronts[2] == [4]

    cd = eo.calculate_crowding_distance(F, fronts[0])
    assert np.isinf(cd[0]) and np.isinf(cd[2])
    assert np.isfinite(cd[1]) and cd[1] > 0.0


def test_exact_hypervolume_and_igd():
    # Single point [0.2, 0.4] w.r.t. ref [1.0, 1.0] -> area = 0.8 * 0.6 = 0.48
    hv_single = eo.compute_hypervolume(np.array([[0.2, 0.4]]), np.array([1.0, 1.0]))
    assert np.isclose(hv_single, 0.48, atol=1e-12)

    # Analytical ZDT1 HV w.r.t. [1.1, 1.1]: 1.1*1.1 - int_0^1 (1 - sqrt(x)) dx = 1.21 - 1/3 = 0.876667
    zdt1 = eo.ZDT1(dim=10)
    pf_dense = zdt1.pareto_front(n_points=4000)
    hv_zdt1 = eo.compute_hypervolume(pf_dense, zdt1.ref_point)
    assert np.isclose(hv_zdt1, 1.21 - 1.0 / 3.0, atol=5e-4)

    # IGD of true PF against itself is zero
    assert np.isclose(eo.compute_igd(pf_dense, pf_dense), 0.0, atol=1e-12)

    # Knee point on convex curve f2 = (1 - f1)^3 lies near symmetric bend f1 ~ 0.25-0.40
    t = np.linspace(0.0, 1.0, 101)
    curve = np.column_stack([t, (1.0 - t) ** 3])
    knee_idx = eo.find_knee_point(curve)
    assert 20 <= knee_idx <= 45


# ==============================================================================
# 4. Evolutionary & Surrogate-Assisted Optimizers
# ==============================================================================


def test_heoa_convergence_on_three_bar_truss():
    prob = eo.ThreeBarTruss()
    opt = eo.HEOA(pop_size=40, max_evals=1200, seed=42)
    res = opt.optimize(prob)
    assert res.is_feasible
    assert res.cv_best == 0.0
    assert res.n_evals == 1200
    assert abs(res.f_best - prob.f_opt) < 0.05


def test_surrogates_and_acquisition_criteria():
    rng = np.random.default_rng(7)
    lb, ub = np.array([0.0, 0.0]), np.array([1.0, 1.0])
    X_train = rng.uniform(0.0, 1.0, size=(25, 2))
    Y_train = np.column_stack([
        np.sin(3.0 * X_train[:, 0]) + X_train[:, 1] ** 2,
        X_train[:, 0] + X_train[:, 1] - 1.0,
    ])

    for surr in [
        eo.GaussianProcessSurrogate(lb, ub, n_restarts=2, seed=7),
        eo.DeepEnsembleSurrogate(lb, ub, n_members=4, epochs=120, seed=7),
    ]:
        surr.fit(X_train, Y_train)
        mu, std = surr.predict(X_train[:5])
        assert mu.shape == (5, 2)
        assert std.shape == (5, 2)
        assert np.all(std > 0.0)

        cei = eo.constrained_expected_improvement(
            mu[:, 0], std[:, 0], mu[:, 1:], std[:, 1:], f_best=0.2
        )
        assert cei.shape == (5,)
        assert np.all(cei >= 0.0)


def test_de_pso_and_moead_baselines():
    truss = eo.ThreeBarTruss()
    de_res = eo.DE(pop_size=40, max_evals=1200, seed=5).optimize(truss)
    pso_res = eo.PSO(pop_size=40, max_evals=1200, seed=5).optimize(truss)
    assert de_res.is_feasible and abs(de_res.f_best - truss.f_opt) < 0.05
    assert pso_res.is_feasible and abs(pso_res.f_best - truss.f_opt) < 0.25

    zdt1 = eo.ZDT1(dim=8)
    moead_res = eo.MOEAD(pop_size=60, max_evals=1800, seed=3).optimize(zdt1, track_hv=False)
    hv_m = eo.compute_hypervolume(moead_res.F_pareto, zdt1.ref_point)
    assert hv_m > 0.78
    # Verify MOEA/D covers the full [0, 1] Pareto front including f1 > 0.85
    assert np.max(moead_res.F_pareto[:, 0]) > 0.85


def test_sa_heoa_deep_ensemble_pure_budget():
    prob = eo.ThreeBarTruss()
    budget = 72
    sa_dens = eo.SurrogateAssistedHEOA(
        max_evals=budget,
        n_init=24,
        surrogate_type="deep_ensemble",
        infill_per_iter=12,
        inner_pop_size=24,
        inner_max_evals=192,
        seed=11,
    )
    res = sa_dens.optimize(prob)
    assert res.algorithm == "SA-HEOA-DEns"
    assert res.n_evals == budget
    assert len(res.evaluated_X) == budget
    assert res.is_feasible


def test_sa_heoa_strict_budget_and_efficiency():
    prob = eo.ThreeBarTruss()
    budget = 90
    sa_heoa = eo.SurrogateAssistedHEOA(
        max_evals=budget, n_init=20, surrogate_type="gp", seed=12
    )
    res = sa_heoa.optimize(prob)
    assert res.n_evals == budget
    assert len(res.evaluated_X) == budget
    assert res.is_feasible
    assert abs(res.f_best - prob.f_opt) < 0.05


def test_sa_nsga2_budget_and_bromate_compliance():
    aop = eo.AOPOzonationKineticsMOO()
    budget = 96
    sa_nsga2 = eo.SurrogateAssistedNSGA2(
        max_evals=budget,
        n_init=32,
        infill_per_iter=8,
        inner_pop_size=40,
        inner_max_evals=400,
        seed=21,
    )
    res = sa_nsga2.optimize(aop)
    assert res.n_evals == budget
    assert len(res.evaluated_X) == budget
    assert len(res.F_pareto) >= 5
    # Every returned Pareto solution must satisfy [BrO3-] <= 10 ug/L (g_1 <= 0)
    assert np.all(res.G_pareto <= 1e-9)
    hv = eo.compute_hypervolume(res.F_pareto, aop.ref_point)
    assert hv > 0.03


def test_shifted_rotated_zdt1_interior_nonseparable_geometry():
    prob = eo.ShiftedRotatedZDT1(dim=8, center=0.35, rotation_seed=2026)
    # Orthogonal rotation matrix Q^T Q == I
    np.testing.assert_allclose(prob.rotation.T @ prob.rotation, np.eye(7), atol=1e-12)
    # Interior Pareto point x_2..x_8 = 0.35 achieves g = 1, f2 = 1 - sqrt(f1)
    x_int = np.array([0.25, 0.35, 0.35, 0.35, 0.35, 0.35, 0.35, 0.35])
    f_int, g_int = prob.evaluate(x_int)
    np.testing.assert_allclose(f_int, [0.25, 0.50], atol=1e-12)
    assert g_int.shape == (0,)
    # Boundary clipping to x_2..x_8 = 0 must strictly penalize f2 (g > 4)
    x_zero = np.zeros(8)
    x_zero[0] = 0.25
    f_zero, _ = prob.evaluate(x_zero)
    assert f_zero[1] > 2.0


def test_held_out_benchmark_protocol_and_archived_fronts():
    path = Path(__file__).resolve().parents[1] / "results" / "small_budget_tuning.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    assert set(report["test_seeds"]).isdisjoint(report["tuning_seeds"])
    n_ref = int(report.get("reference_front_points", 1000))
    problems = {
        k: eo.build_moo_benchmark(k)
        for k in ("aop_ozonation", "zdt1", "zdt3", "shifted_rotated_zdt1")
    }
    fronts = {k: prob.pareto_front(n_points=n_ref) for k, prob in problems.items()}
    for problem_name, selections in report["selections"].items():
        for alg, selection in selections.items():
            grid = report["candidate_grid"][alg]
            tuning = [r for r in report["tuning_runs"] if r["problem"] == problem_name and r["algorithm"] == alg]
            scores = []
            for candidate in grid:
                matches = [r for r in tuning if r["parameters"] == candidate]
                assert sorted(r["seed"] for r in matches) == report["tuning_seeds"]
                scores.append(np.mean([r["hv_ratio_pct"] for r in matches]))
            assert grid[int(np.argmax(scores))] == selection["parameters"]
    for row in report["test_runs"]:
        problem = problems[row["problem"]]
        if row["configuration"] == "tuned":
            assert row["parameters"] == report["selections"][row["problem"]][row["algorithm"]]["parameters"]
        assert row["seed"] in report["test_seeds"]
        assert row["n_evals"] == report["budget_per_run"]
        if not row["n_feasible_pareto"]:
            assert row["hv"] == 0 and row["igd"] is None
            continue
        objectives, constraints = problem.evaluate(np.asarray(row["front_x"]))
        np.testing.assert_allclose(objectives, row["front_f"], rtol=1e-10, atol=1e-12)
        assert np.all(eo.compute_cv(constraints) <= 0)
        assert eo.compute_hypervolume(objectives, problem.ref_point) == pytest.approx(row["hv"])
        assert eo.compute_igd(objectives, fronts[row["problem"]]) == pytest.approx(row["igd"], abs=1e-5)


# ==============================================================================
# 5. Extended Edge-Case, Algorithmic, Statistical & Consistency Tests
# ==============================================================================


def test_1d_and_3d_exact_hypervolume():
    # 1D HV
    assert eo.compute_hypervolume(np.array([[0.3], [0.6]]), np.array([1.0])) == pytest.approx(0.7)

    # 3D exact inclusion-exclusion with two overlapping boxes and tied z-coordinates
    # Box A: [0.2, 0.3, 0.4] -> [1, 1, 1] vol = 0.8 * 0.7 * 0.6 = 0.336
    # Box B: [0.5, 0.1, 0.4] -> [1, 1, 1] vol = 0.5 * 0.9 * 0.6 = 0.270
    # Intersection A & B: [0.5, 0.3, 0.4] -> [1, 1, 1] vol = 0.5 * 0.7 * 0.6 = 0.210
    # Union A U B = 0.336 + 0.270 - 0.210 = 0.396
    F_3d_tied = np.array([[0.2, 0.3, 0.4], [0.5, 0.1, 0.4]])
    ref_3d = np.array([1.0, 1.0, 1.0])
    assert eo.compute_hypervolume(F_3d_tied, ref_3d) == pytest.approx(0.396, abs=1e-12)

    # Add a third box C: [0.1, 0.8, 0.2] -> [1, 1, 1]
    # Exact Monte-Carlo-free 3D grid integration over unique coordinate slabs
    F_3d = np.array([[0.2, 0.3, 0.4], [0.5, 0.1, 0.4], [0.1, 0.8, 0.2]])
    xs = sorted({0.1, 0.2, 0.5, 1.0})
    ys = sorted({0.1, 0.3, 0.8, 1.0})
    zs = sorted({0.2, 0.4, 1.0})
    exact_vol = 0.0
    for i in range(len(xs) - 1):
        for j in range(len(ys) - 1):
            for k in range(len(zs) - 1):
                mid = np.array([0.5 * (xs[i] + xs[i + 1]), 0.5 * (ys[j] + ys[j + 1]), 0.5 * (zs[k] + zs[k + 1])])
                if np.any(np.all(F_3d <= mid, axis=1)):
                    exact_vol += (xs[i + 1] - xs[i]) * (ys[j + 1] - ys[j]) * (zs[k + 1] - zs[k])
    assert eo.compute_hypervolume(F_3d, ref_3d) == pytest.approx(exact_vol, abs=1e-12)


def test_sa_nsga2_deep_ensemble_budget_and_feasibility():
    aop = eo.AOPOzonationKineticsMOO()
    budget = 64
    opt = eo.SurrogateAssistedNSGA2(
        max_evals=budget,
        n_init=32,
        surrogate_type="deep_ensemble",
        infill_per_iter=8,
        inner_pop_size=24,
        inner_max_evals=144,
        ensemble_members=3,
        ensemble_hidden_dim=32,
        ensemble_epochs=40,
        seed=17,
    )
    res = opt.optimize(aop, track_hv=True)
    assert res.algorithm == "SA-NSGA-II-DEns"
    assert res.n_evals == budget
    assert len(res.evaluated_X) == budget
    assert len(res.F_pareto) >= 1
    assert np.all(res.G_pareto <= 1e-9)
    # Returned X_pop must be an independent copy of X_pareto
    assert res.X_pop is not res.X_pareto


def test_gp_duplicate_points_constant_target_and_nan_guard():
    gp = eo.GaussianProcessSurrogate([0.0, 0.0], [1.0, 1.0], nugget=0.0, seed=0)
    X_dup = np.array([[0.5, 0.5], [0.5, 0.5], [0.2, 0.8], [0.8, 0.2]])
    Y_dup = np.array([[1.0, 5.0], [1.0, 5.0], [2.0, 5.0], [3.0, 5.0]])
    gp.fit(X_dup, Y_dup)
    assert gp.effective_nugget_ > 0.0
    mu, std = gp.predict(np.array([[0.5, 0.5], [0.4, 0.6]]))
    assert np.all(np.isfinite(mu)) and np.all(np.isfinite(std))
    assert np.allclose(mu[:, 1], 5.0, atol=1e-6)
    assert np.all(std > 0.0)

    with pytest.raises(ValueError):
        gp.fit(np.array([[0.5, np.nan], [0.2, 0.8]]), np.array([[1.0], [2.0]]))


def test_deep_ensemble_kaiming_init_local_rng_and_edge_cases():
    import torch

    torch.manual_seed(12345)
    state_before = torch.random.get_rng_state().clone()
    surr = eo.DeepEnsembleSurrogate([0.0, 0.0], [1.0, 1.0], n_members=5, hidden_dim=64, epochs=20, seed=7)
    # Single-sample edge case should not crash
    surr.fit(np.array([[0.5, 0.5]]), np.array([[1.0, -0.5]]))
    mu1, std1 = surr.predict(np.array([[0.5, 0.5]]))
    assert np.all(np.isfinite(mu1)) and np.all(np.isfinite(std1))
    # Global PyTorch RNG state must be completely untouched
    assert torch.equal(state_before, torch.random.get_rng_state())

    # Verify true fan_in=in_dim Kaiming init scale on fresh _VectorizedEnsembleMLP
    from evoopt.surrogate import _VectorizedEnsembleMLP

    gen = torch.Generator(device="cpu")
    gen.manual_seed(0)
    mlp = _VectorizedEnsembleMLP(n_members=32, in_dim=2, out_dim=1, hidden_dim=64, generator=gen)
    empirical_std = float(mlp.w1.detach().std().item())
    # True sqrt(2 / in_dim) = 1.0 (whereas buggy fan_in=64 gave ~0.177)
    assert 0.85 < empirical_std < 1.15


def test_crowding_distance_zeros_duplicates_and_nsga2_no_clone_evals():
    # Boundary duplicate [0.0, 1.0] twice and interior duplicate [0.5, 0.5] twice
    F = np.array([
        [0.0, 1.0],
        [0.0, 1.0],
        [0.3, 0.7],
        [0.5, 0.5],
        [0.5, 0.5],
        [1.0, 0.0],
    ])
    cd = eo.calculate_crowding_distance(F, list(range(len(F))))
    assert np.isinf(cd[0]) and cd[1] == 0.0
    assert cd[2] > 0.0
    assert cd[3] > 0.0 and cd[4] == 0.0
    assert np.isinf(cd[5])

    # Small-population NSGA-II should waste 0 evaluations on exact clones
    rz = eo.build_moo_benchmark("shifted_rotated_zdt1")
    res = eo.NSGA2(pop_size=10, max_evals=120, seed=42).optimize(rz, track_hv=True)
    n_unique = len(np.unique(np.round(res.evaluated_X, 9), axis=0))
    assert n_unique == res.n_evals == 120
    assert len(res.history_hv) == len(res.history_evals)
    # Incremental HV tracking must be monotonically non-decreasing
    assert np.all(np.diff(res.history_hv) >= -1e-12)


def test_nan_oob_and_invalid_arg_guards():
    from evoopt.optimizers import polynomial_mutation, sbx_crossover

    # NaN must never enter Front 0 or be marked Pareto-efficient
    F_nan = np.array([[0.1, 0.9], [0.5, 0.5], [np.nan, np.nan]])
    fronts = eo.fast_non_dominated_sort(F_nan)
    assert 2 not in fronts[0]
    assert fronts[-1] == [2]
    eff = eo.is_pareto_efficient(F_nan)
    assert list(eff) == [True, True, False]

    # Out-of-bounds inputs + fractional eta_m / eta_c must produce finite in-bound values
    rng = np.random.default_rng(0)
    lb, ub = np.array([0.0, 0.0]), np.array([1.0, 1.0])
    mut = polynomial_mutation(np.array([-0.5, 1.5]), lb, ub, rng, eta_m=20.5, prob_m=1.0)
    assert np.all(np.isfinite(mut)) and np.all(mut >= lb) and np.all(mut <= ub)
    c1, c2 = sbx_crossover(np.array([-0.3, 1.2]), np.array([1.4, -0.2]), lb, ub, rng, eta_c=20.5, prob_c=1.0)
    assert np.all(np.isfinite(c1)) and np.all(np.isfinite(c2))
    assert np.all(c1 >= lb) and np.all(c1 <= ub)

    # Dimension / empty / parameter validation guards
    with pytest.raises(ValueError):
        eo.is_pareto_efficient(np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        eo.find_knee_point(np.empty((0, 2)))
    with pytest.raises(ValueError):
        eo.find_knee_point(np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        eo.DE(pop_size=3, max_evals=100)
    with pytest.raises(ValueError):
        eo.HEOA(pop_size=1, max_evals=100)
    with pytest.raises(ValueError):
        eo.MOEAD(pop_size=10, max_evals=100, n_neighbors=1)
    with pytest.raises(ValueError):
        eo.NSGA2(pop_size=10, max_evals=0)


def test_constraint_handlers_is_better_ranking_and_penalized():
    f = np.array([10.0, 2.0, 5.0, 1.0])
    G = np.array([
        [-0.1, -10.0],     # feasible, f=10
        [0.01, -5.0],      # small g1 violation
        [-0.2, 5000.0],    # large g2 violation (different order of magnitude)
        [0.5, 10000.0],    # both violated
    ])
    deb = eo.DebFeasibilityRules(feas_tol=0.02)
    deb_pen = deb.penalized_objective(f, G)
    # Under feas_tol=0.02, row 1 (g1=0.01) is feasible and has smaller f=2 < 10
    assert deb_pen[1] < deb_pen[0] < deb_pen[2]

    eps_h = eo.EpsilonConstraintHandler(theta_quantile=0.5, cp=3.0, cutoff_ratio=0.6)
    eps_h.initialize(f, G)
    assert eps_h.is_better(f[0], G[0], f[3], G[3], progress=0.8)
    ranked_eps = eps_h.rank_population(f, G, progress=0.8)
    assert ranked_eps[0] == 0
    pen_eps = eps_h.penalized_objective(f, G, progress=0.8)
    assert pen_eps[0] < pen_eps[1]

    pen_h = eo.AdaptivePenaltyConstraintHandler()
    pen_h.initialize(f, G)
    assert pen_h.is_better(f[0], G[0], f[3], G[3], progress=0.9)
    ranked_pen = pen_h.rank_population(f, G, progress=0.9)
    assert ranked_pen[0] == 0


def test_problem_cache_immutability_and_zdt2():
    aop = eo.AOPOzonationKineticsMOO()
    pf1 = aop.pareto_front(n_points=50)
    pf1_orig = pf1.copy()
    pf1[:] = -999.0
    pf2 = aop.pareto_front(n_points=50)
    np.testing.assert_allclose(pf2, pf1_orig)

    pf_unc = aop.unconstrained_pareto_front(n_points=50)
    assert pf_unc.shape == (50, 2)
    assert eo.compute_hypervolume(pf_unc, aop.ref_point) >= eo.compute_hypervolume(pf2, aop.ref_point)

    zdt2 = eo.ZDT2(dim=8)
    assert zdt2.reference_hypervolume() == pytest.approx(1.21 - 2.0 / 3.0, abs=1e-12)


def test_editorial_style_holm_precision_and_qa_gates():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from evoopt.editorial_style import MM, apply_editorial_rc, enforce_qa_gates, holm_adjust, paired_bootstrap_ci

    # Full float64 precision (must NOT round tiny p-values to 0.0)
    adj = holm_adjust([1e-7, 2e-7])
    assert adj[0] == pytest.approx(2e-7, rel=1e-12)
    assert adj[1] == pytest.approx(2e-7, rel=1e-12)
    exact_4 = holm_adjust([2.0 / (2 ** 20)] * 4)
    assert exact_4[0] == pytest.approx(4.0 * 2.0 / (2 ** 20), rel=1e-12)

    with pytest.raises(ValueError):
        holm_adjust([0.05, float("nan")])
    with pytest.raises(ValueError):
        holm_adjust([-0.01, 0.5])
    with pytest.raises(ValueError):
        paired_bootstrap_ci([])

    apply_editorial_rc()
    fig, ax = plt.subplots(figsize=(190 * MM, 80 * MM), dpi=150)
    fig.subplots_adjust(left=0.12, right=0.95, bottom=0.18, top=0.82)
    (ln,) = ax.plot([0, 1], [0, 1], label="Series A")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    fig.legend([ln], ["Series A"], loc="upper center", frameon=False, fontsize=9.5)
    fig.canvas.draw()
    enforce_qa_gates(fig, min_pt=9.0)
    plt.close(fig)

    # Figure legend below min_pt must fail enforce_qa_gates
    fig_bad, ax_bad = plt.subplots(figsize=(190 * MM, 80 * MM), dpi=150)
    fig_bad.subplots_adjust(left=0.12, right=0.95, bottom=0.18, top=0.82)
    (ln2,) = ax_bad.plot([0, 1], [0, 1], label="Tiny")
    fig_bad.legend([ln2], ["Tiny"], loc="upper center", frameon=False, fontsize=6.0)
    fig_bad.canvas.draw()
    with pytest.raises(AssertionError):
        enforce_qa_gates(fig_bad, min_pt=9.0)
    plt.close(fig_bad)


def test_sa_heoa_tail_infill_diversity():
    prob = eo.ThreeBarTruss()
    res = eo.SurrogateAssistedHEOA(
        max_evals=60, n_init=24, surrogate_type="gp", infill_per_iter=6, seed=0
    ).optimize(prob)
    span = prob.ub - prob.lb
    Xn = (res.evaluated_X - prob.lb) / span
    tail_dists = []
    for idx in range(24, len(Xn)):
        if (idx - 24) % 6 >= 3:
            tail_dists.append(float(np.min(np.linalg.norm(Xn[:idx] - Xn[idx], axis=1))))
    # CEI MaxMin repulsion prevents near-duplicate tail collapse (< 1e-2)
    assert np.mean(np.array(tail_dists) < 1e-2) < 0.15


def test_tune_small_budget_cli_flags():
    import importlib
    mod = importlib.import_module("scripts.tune_small_budget")
    a_default = mod.parse_args([])
    assert not a_default.force and not a_default.resume
    a_force = mod.parse_args(["--force", "--workers", "2"])
    assert a_force.force and a_force.workers == 2
    a_resume = mod.parse_args(["--resume"])
    assert a_resume.resume


def test_readme_numbers_match_results_artifacts():
    root = Path(__file__).resolve().parents[1]
    readme = (root / "README.md").read_text(encoding="utf-8")
    mc = json.loads((root / "results" / "matched_controls.json").read_text(encoding="utf-8"))
    sb = json.loads((root / "results" / "small_budget_tuning.json").read_text(encoding="utf-8"))
    eb = json.loads((root / "results" / "engineering_opt_benchmark.json").read_text(encoding="utf-8"))

    # Verify Table 1 exact matched 160-eval medians and gaps appear verbatim in README
    fmt_f = {
        "three_bar_truss": lambda v: f"{v:.4f}",
        "tension_compression_spring": lambda v: f"{v:.6f}",
        "pressure_vessel": lambda v: f"{v:.2f}",
    }
    fmt_g = {
        "three_bar_truss": lambda v: f"{v:.4f}%",
        "tension_compression_spring": lambda v: f"{v:.2f}%",
        "pressure_vessel": lambda v: f"{v:.2f}%",
    }
    for pk in ("three_bar_truss", "tension_compression_spring", "pressure_vessel"):
        for alg in ("SA-HEOA", "SA-HEOA-DEns", "HEOA_160", "DE_160", "PSO_160"):
            rec = mc["so_matched_160_summary"][pk][alg]
            assert fmt_f[pk](rec["median_f"]) in readme, f"Missing median_f for {pk}/{alg}"
            assert fmt_g[pk](rec["median_rel_gap_pct"]) in readme, f"Missing median_gap for {pk}/{alg}"

    # Verify Table 2 exact default -> tuned & SA-NSGA-II HV ratios and paired CIs
    for pk in ("aop_ozonation", "zdt1", "zdt3", "shifted_rotated_zdt1"):
        s = sb["summaries"][pk]
        ns_str = f"{s['NSGA-II default']['mean_hv_ratio_pct']:.2f}% → {s['NSGA-II tuned']['mean_hv_ratio_pct']:.2f}%"
        mo_str = f"{s['MOEA/D default']['mean_hv_ratio_pct']:.2f}% → {s['MOEA/D tuned']['mean_hv_ratio_pct']:.2f}%"
        sa_str = f"{s['SA-NSGA-II fixed']['mean_hv_ratio_pct']:.2f}%"
        assert ns_str in readme, f"Missing NSGA-II Table 2 entry {ns_str} for {pk}"
        assert mo_str in readme, f"Missing MOEA/D Table 2 entry {mo_str} for {pk}"
        assert sa_str in readme, f"Missing SA-NSGA-II Table 2 entry {sa_str} for {pk}"

    for ht in mc["heldout_small_budget_holm_tests"]:
        gain_str = f"+{ht['mean_delta_pp']:.2f} pp [{ht['ci95_pp'][0]:.2f}, {ht['ci95_pp'][1]:.2f}]"
        assert gain_str in readme, f"Missing Table 2 gain/CI {gain_str}"

    # Verify Table 3 excludes unconstrained SA_no_beta_g and matches ablation HV ratios
    assert "N/A (unconstrained)" in readme
    assert "SA_no_beta_g" not in mc["moo_220_component_ablation"]["shifted_rotated_zdt1"]
    assert mc["holm_family_sizes"]["moo_220_component_contrasts"] == 7
    for pk, variants in [
        ("aop_ozonation", ("SA_full", "SA_no_beta_g", "SA_gp_mean", "Tuned_NSGA2")),
        ("shifted_rotated_zdt1", ("SA_full", "SA_gp_mean", "Tuned_NSGA2")),
    ]:
        for v in variants:
            hv_s = f"{mc['moo_220_component_ablation'][pk][v]['mean_hv_ratio_pct']:.2f}%"
            assert hv_s in readme, f"Missing Table 3 HV {hv_s} for {pk}/{v}"

    # Verify 2,400-eval MOEA/D vs 220-eval SA-NSGA-II AOP metrics from engineering_opt_benchmark.json
    aop_mo2400 = next(
        r for r in eb["multi_objective_benchmarks"]
        if r["Problem"] == "AOP Ozonation Kinetics MOO" and r["Algorithm"] == "MOEA/D" and r["True_Evaluations"] == 2400
    )
    aop_sa220 = next(
        r for r in eb["multi_objective_benchmarks"]
        if r["Problem"] == "AOP Ozonation Kinetics MOO" and r["Algorithm"] == "SA-NSGA-II" and r["True_Evaluations"] == 220
    )
    assert f"{aop_mo2400['HV_Ratio_Pct']:.2f}%" in readme
    assert f"{aop_sa220['HV_Ratio_Pct']:.2f}%" in readme

