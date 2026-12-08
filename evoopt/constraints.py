"""
Canonical Constraint-Handling Mechanisms for Evolutionary Optimization.

Implements:
  1. Deb's Feasibility Rules (Deb, 2000): Parameter-free tournament dominance
     comparing constraint violation CV(x) first and objective value f(x) second.
  2. Adaptive Penalty Function: Dynamic annealing penalty coefficient scaling
     with evolutionary generation t / T_max.
  3. Epsilon-Constraint Method (Takahama & Sakai, 2006): Decayed epsilon(t)
     relaxation schedule enabling smooth traversal of narrow feasible regions.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional
import numpy as np


def compute_cv(
    G: np.ndarray,
    tol: float = 0.0,
    scales: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute total inequality constraint violation CV(x) = sum_j max(0, g_j(x) - tol) / s_j.

    Non-finite constraint entries are treated as infinite violation so NaN/Inf
    never masquerade as feasible.
    """
    G_arr = np.asarray(G, dtype=np.float64)
    if G_arr.size == 0:
        return np.zeros(G_arr.shape[:-1], dtype=np.float64)
    viol = np.where(np.isfinite(G_arr), np.maximum(0.0, G_arr - tol), np.inf)
    if scales is not None:
        s_arr = np.asarray(scales, dtype=np.float64)
        safe_scales = np.where(np.isfinite(s_arr) & (s_arr > 1e-12), s_arr, 1.0)
        viol = viol / safe_scales
    return np.sum(viol, axis=-1)


def _estimate_constraint_scales(G_init: np.ndarray) -> Optional[np.ndarray]:
    """Estimate per-constraint positive-violation scale from initial population."""
    G_arr = np.asarray(G_init, dtype=np.float64)
    if G_arr.ndim != 2 or G_arr.shape[1] == 0:
        return None
    n_con = G_arr.shape[1]
    scales = np.ones(n_con, dtype=np.float64)
    for j in range(n_con):
        col = G_arr[:, j]
        pos = col[np.isfinite(col) & (col > 0.0)]
        if len(pos) > 0:
            s = float(np.percentile(pos, 75))
            if s <= 1e-12:
                s = float(np.max(pos))
            scales[j] = max(s, 1e-12)
        else:
            fin = np.abs(col[np.isfinite(col)])
            if len(fin) > 0:
                scales[j] = max(float(np.median(fin)), 1e-12)
    return scales


class ConstraintHandler(ABC):
    """Abstract interface for constraint-handling strategies in evolutionary search."""

    name: str = "BaseConstraintHandler"

    def initialize(self, f_init: np.ndarray, G_init: np.ndarray) -> None:
        """Optional hook called on initial population."""

    @abstractmethod
    def is_better(
        self,
        f_a: float,
        g_a: np.ndarray,
        f_b: float,
        g_b: np.ndarray,
        progress: float = 0.0,
    ) -> bool:
        """Return True if candidate A is strictly better than candidate B."""

    @abstractmethod
    def rank_population(
        self,
        f: np.ndarray,
        G: np.ndarray,
        progress: float = 0.0,
    ) -> np.ndarray:
        """Return indices sorting population from best (index 0) to worst."""

    def penalized_objective(
        self,
        f: np.ndarray,
        G: np.ndarray,
        progress: float = 0.0,
    ) -> np.ndarray:
        """Return scalarized fitness values suitable for continuous ranking."""
        f_arr = np.asarray(f, dtype=np.float64)
        cv = compute_cv(G)
        feasible = (cv <= 0.0) & np.isfinite(f_arr)
        f_fin = f_arr[np.isfinite(f_arr)]
        f_max = (
            float(np.max(f_arr[feasible]))
            if np.any(feasible)
            else (float(np.max(f_fin)) if len(f_fin) > 0 else 0.0)
        )
        f_scale = max(float(np.ptp(f_fin)) if len(f_fin) > 1 else abs(f_max), 1e-8)
        return np.where(feasible, f_arr, f_max + f_scale * (1.0 + cv))


class DebFeasibilityRules(ConstraintHandler):
    """Deb's Parameter-Free Feasibility Rules (Deb, CMAME 2000).

    Pairwise comparison between solutions x_a and x_b:
      1. If both are feasible (CV == 0), the one with smaller f(x) wins.
      2. If one is feasible and the other is infeasible, the feasible one wins.
      3. If both are infeasible (CV > 0), the one with smaller CV(x) wins.
    """

    name = "DebFeasibilityRules"

    def __init__(
        self,
        feas_tol: float = 0.0,
        normalize_constraints: bool = False,
    ) -> None:
        self.feas_tol = float(feas_tol)
        self.normalize_constraints = bool(normalize_constraints)
        self._g_scales: Optional[np.ndarray] = None

    def initialize(self, f_init: np.ndarray, G_init: np.ndarray) -> None:
        self._g_scales = (
            _estimate_constraint_scales(G_init) if self.normalize_constraints else None
        )

    def _cv(self, G: np.ndarray) -> np.ndarray:
        return compute_cv(G, tol=self.feas_tol, scales=self._g_scales)

    def penalized_objective(
        self,
        f: np.ndarray,
        G: np.ndarray,
        progress: float = 0.0,
    ) -> np.ndarray:
        f_arr = np.asarray(f, dtype=np.float64)
        cv = self._cv(G)
        feasible = (cv <= 0.0) & np.isfinite(f_arr)
        f_fin = f_arr[np.isfinite(f_arr)]
        f_max = (
            float(np.max(f_arr[feasible]))
            if np.any(feasible)
            else (float(np.max(f_fin)) if len(f_fin) > 0 else 0.0)
        )
        f_scale = max(float(np.ptp(f_fin)) if len(f_fin) > 1 else abs(f_max), 1e-8)
        return np.where(feasible, f_arr, f_max + f_scale * (1.0 + cv))

    def is_better(
        self,
        f_a: float,
        g_a: np.ndarray,
        f_b: float,
        g_b: np.ndarray,
        progress: float = 0.0,
    ) -> bool:
        cv_a = float(self._cv(g_a))
        cv_b = float(self._cv(g_b))
        feas_a = (cv_a <= 0.0) and bool(np.isfinite(f_a))
        feas_b = (cv_b <= 0.0) and bool(np.isfinite(f_b))

        if feas_a and feas_b:
            return f_a < f_b
        if feas_a and not feas_b:
            return True
        if not feas_a and feas_b:
            return False
        if abs(cv_a - cv_b) > 1e-15:
            return cv_a < cv_b
        return f_a < f_b

    def rank_population(
        self,
        f: np.ndarray,
        G: np.ndarray,
        progress: float = 0.0,
    ) -> np.ndarray:
        f_arr = np.asarray(f, dtype=np.float64)
        cv = self._cv(G)
        f_safe = np.where(np.isfinite(f_arr), f_arr, np.inf)
        # Lexicographic sort: primary key is cv (0 for all feasible), secondary key is f
        return np.lexsort((f_safe, cv))


class AdaptivePenaltyConstraintHandler(ConstraintHandler):
    """Dynamic Annealing Penalty Constraint Handler with Optional Constraint Scaling.

    Computes penalized fitness:
        F_pen(x, t) = f(x) + lambda(t) * (CV_norm(x) + CV_norm(x)^2)
    where lambda(t) = base_penalty * (1 + alpha * (t / T_max)^beta) * scale_f
    adapts automatically to objective scale, constraint magnitudes, and progress.
    """

    name = "AdaptivePenalty"

    def __init__(
        self,
        base_penalty: float = 50.0,
        alpha: float = 200.0,
        beta: float = 2.0,
        normalize_constraints: bool = True,
    ) -> None:
        self.base_penalty = float(base_penalty)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.normalize_constraints = bool(normalize_constraints)
        self._f_scale = 1.0
        self._g_scales: Optional[np.ndarray] = None

    def initialize(self, f_init: np.ndarray, G_init: np.ndarray) -> None:
        f_arr = np.asarray(f_init, dtype=np.float64)
        f_fin = f_arr[np.isfinite(f_arr)]
        if len(f_fin) > 0:
            span = float(np.percentile(f_fin, 75) - np.percentile(f_fin, 25))
            med = float(np.median(np.abs(f_fin)))
            self._f_scale = max(med, span, 1e-8)
        else:
            self._f_scale = 1.0
        self._g_scales = (
            _estimate_constraint_scales(G_init) if self.normalize_constraints else None
        )

    def _penalty_factor(self, progress: float) -> float:
        p = float(np.clip(progress, 0.0, 1.0))
        return self._f_scale * self.base_penalty * (1.0 + self.alpha * (p ** self.beta))

    def penalized_objective(
        self,
        f: np.ndarray,
        G: np.ndarray,
        progress: float = 0.0,
    ) -> np.ndarray:
        f_arr = np.asarray(f, dtype=np.float64)
        cv = compute_cv(G, scales=self._g_scales)
        lam = self._penalty_factor(progress)
        return f_arr + lam * (cv + np.square(cv))

    def is_better(
        self,
        f_a: float,
        g_a: np.ndarray,
        f_b: float,
        g_b: np.ndarray,
        progress: float = 0.0,
    ) -> bool:
        cv_a = float(compute_cv(g_a, scales=self._g_scales))
        cv_b = float(compute_cv(g_b, scales=self._g_scales))
        lam = self._penalty_factor(progress)
        pen_a = f_a + lam * (cv_a + cv_a * cv_a)
        pen_b = f_b + lam * (cv_b + cv_b * cv_b)
        if not np.isfinite(pen_a):
            return False
        if not np.isfinite(pen_b):
            return True
        return pen_a < pen_b

    def rank_population(
        self,
        f: np.ndarray,
        G: np.ndarray,
        progress: float = 0.0,
    ) -> np.ndarray:
        pen = self.penalized_objective(f, G, progress)
        pen_safe = np.where(np.isfinite(pen), pen, np.inf)
        return np.argsort(pen_safe)


class EpsilonConstraintHandler(ConstraintHandler):
    """Takahama & Sakai's Decayed Epsilon-Constraint Method.

    Relaxes feasibility up to threshold epsilon(t):
        epsilon(t) = epsilon_0 * (1 - t / T_c)^cp   if t / T_max < cutoff_ratio
        epsilon(t) = 0                              otherwise
    where epsilon_0 is the theta-quantile of initial population constraint violations.
    """

    name = "EpsilonConstraint"

    def __init__(
        self,
        theta_quantile: float = 0.25,
        cp: float = 5.0,
        cutoff_ratio: float = 0.65,
        normalize_constraints: bool = True,
    ) -> None:
        self.theta_quantile = float(theta_quantile)
        self.cp = float(cp)
        self.cutoff_ratio = float(cutoff_ratio)
        self.normalize_constraints = bool(normalize_constraints)
        self.eps_0: float = 0.1
        self._g_scales: Optional[np.ndarray] = None

    def initialize(self, f_init: np.ndarray, G_init: np.ndarray) -> None:
        self._g_scales = (
            _estimate_constraint_scales(G_init) if self.normalize_constraints else None
        )
        cv = compute_cv(G_init, scales=self._g_scales)
        positive_cv = cv[np.isfinite(cv) & (cv > 0.0)]
        if len(positive_cv) > 0:
            self.eps_0 = float(np.quantile(positive_cv, self.theta_quantile))
        else:
            self.eps_0 = 0.0

    def epsilon_level(self, progress: float) -> float:
        p = float(np.clip(progress, 0.0, 1.0))
        if p >= self.cutoff_ratio or self.eps_0 <= 0.0:
            return 0.0
        return self.eps_0 * ((1.0 - p / self.cutoff_ratio) ** self.cp)

    def penalized_objective(
        self,
        f: np.ndarray,
        G: np.ndarray,
        progress: float = 0.0,
    ) -> np.ndarray:
        f_arr = np.asarray(f, dtype=np.float64)
        eps = self.epsilon_level(progress)
        cv = compute_cv(G, scales=self._g_scales)
        eff_cv = np.where(cv <= eps, 0.0, cv)
        eff_feas = (eff_cv <= 0.0) & np.isfinite(f_arr)
        f_fin = f_arr[np.isfinite(f_arr)]
        f_max = (
            float(np.max(f_arr[eff_feas]))
            if np.any(eff_feas)
            else (float(np.max(f_fin)) if len(f_fin) > 0 else 0.0)
        )
        f_scale = max(float(np.ptp(f_fin)) if len(f_fin) > 1 else abs(f_max), 1e-8)
        return np.where(eff_feas, f_arr, f_max + f_scale * (1.0 + eff_cv))

    def is_better(
        self,
        f_a: float,
        g_a: np.ndarray,
        f_b: float,
        g_b: np.ndarray,
        progress: float = 0.0,
    ) -> bool:
        eps = self.epsilon_level(progress)
        cv_a = float(compute_cv(g_a, scales=self._g_scales))
        cv_b = float(compute_cv(g_b, scales=self._g_scales))

        eff_cv_a = 0.0 if (cv_a <= eps and np.isfinite(f_a)) else cv_a
        eff_cv_b = 0.0 if (cv_b <= eps and np.isfinite(f_b)) else cv_b

        if eff_cv_a == 0.0 and eff_cv_b == 0.0:
            return f_a < f_b
        if eff_cv_a != eff_cv_b:
            return eff_cv_a < eff_cv_b
        return f_a < f_b

    def rank_population(
        self,
        f: np.ndarray,
        G: np.ndarray,
        progress: float = 0.0,
    ) -> np.ndarray:
        f_arr = np.asarray(f, dtype=np.float64)
        eps = self.epsilon_level(progress)
        cv = compute_cv(G, scales=self._g_scales)
        eff_cv = np.where(cv <= eps, 0.0, cv)
        f_safe = np.where(np.isfinite(f_arr), f_arr, np.inf)
        return np.lexsort((f_safe, eff_cv))


def get_constraint_handler(name: str) -> ConstraintHandler:
    """Factory function for constraint-handling mechanisms."""
    key = name.strip().lower().replace("-", "_").replace(" ", "_")
    if key in ("deb", "deb_feasibility", "deb_feasibility_rules", "feasibility"):
        return DebFeasibilityRules()
    if key in ("penalty", "adaptive_penalty"):
        return AdaptivePenaltyConstraintHandler()
    if key in ("epsilon", "epsilon_constraint", "eps"):
        return EpsilonConstraintHandler()
    raise ValueError(f"Unknown constraint handler: '{name}'")
