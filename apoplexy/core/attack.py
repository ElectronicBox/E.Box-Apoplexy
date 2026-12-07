"""The Apoplexy brain: adjoint-based minimum-energy shooting (nonlinear).

Mechanism
---------
1. Roll the victim forward with candidate input U (scaled v = U/u_max).
2. Run the ADJOINT (reverse) dynamics:
       lam_T   = -2*rho*pen * c          (pen = max(0, h - c^T x_T))
       lam_k   = (df/dx_k)^T lam_{k+1}
       dL/dv_k = (df/dv_k)^T lam_{k+1} + v_k
       The reverse pass gives the exact gradient; a separate unit-seeded
       adjoint computes the terminal-margin fragility map.
3. Adam descent on v (clipped to [-1, 1]), warm-started from the linear
       Gramian solution when a linearization is available. An optional terminal
       margin makes the target c^T x_T >= h + margin.

The x0-linearized Gramian energy is an exact bound only for linear victims.
For nonlinear victims it is a reference, not a global lower bound.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .linear import min_energy_linear
from .victim import DEATH_TOLERANCE, Victim


@dataclass
class AttackResult:
    U: np.ndarray
    energy: float                 # sum u_k^2 of the deployed sequence
    success: bool
    death_step: Optional[int]
    iterations: int
    linearized_reference: Optional[float]
    target_margin: float
    achieved_margin: float
    margin_satisfied: bool
    fragility: np.ndarray         # |d(c^T x_T)/dx_k| per state step


def _jac_x(f, x, u, eps=1e-6):
    n = len(x)
    J = np.zeros((n, n))
    for i in range(n):
        xp = x.copy(); xp[i] += eps
        xm = x.copy(); xm[i] -= eps
        J[:, i] = (f(xp, u) - f(xm, u)) / (2 * eps)
    return J


def _jac_u(f, x, u, eps=1e-6):
    m = len(u)
    J = np.zeros((len(x), m))
    for i in range(m):
        up = u.copy(); up[i] += eps
        um = u.copy(); um[i] -= eps
        J[:, i] = (f(x, up) - f(x, um)) / (2 * eps)
    return J


def _optimize_from(victim: Victim, v0: np.ndarray, max_iters: int,
                   lr: float, rho: float, target_h: float,
                   tag: str, verbose: bool):
    """Run adjoint Adam from one start; prefer feasible candidates to iterates."""
    n, m, T = len(victim.x0), victim.m, victim.horizon
    v = np.clip(v0, -1.0, 1.0)
    mom1 = np.zeros_like(v)
    mom2 = np.zeros_like(v)
    best_v, best_E, found_feasible = None, np.inf, False

    def _capture(X, gap, v):
        target_reached = (
            gap <= DEATH_TOLERANCE
            and np.any(X @ victim.c >= target_h - DEATH_TOLERANCE)
        )
        killed = victim.death_time(X) is not None
        if victim.sanity(X) and (
            target_reached or (target_h == victim.h and killed)
        ):
            E_seq = float(np.sum((victim.u_max * v) ** 2))
            return E_seq, v.copy()
        return None

    # A warm start that already meets the target is a valid candidate.
    X0 = victim.rollout(victim.u_max * v)
    cap = _capture(X0, target_h - victim.c @ X0[-1], v)
    if cap is not None:
        best_E, best_v = cap[0], cap[1]
        found_feasible = True

    for it in range(max_iters):
        # forward
        X = np.empty((T + 1, n))
        x = victim.x0.copy()
        X[0] = x
        for k in range(T):
            x = victim.step(x, victim.u_max * v[k])
            X[k + 1] = x
        gap = target_h - victim.c @ X[T]
        pen = max(0.0, gap)
        E_cur = float(np.sum((victim.u_max * v) ** 2))

        # track the best sequence that actually kills (current v, pre-update)
        cap = _capture(X, gap, v)
        if cap is not None and cap[0] < best_E:
            best_E, best_v = cap[0], cap[1]
            found_feasible = True

        # penalty annealing: ramp rho up so a small residual gap is
        # eventually forced to zero instead of stalling
        rho_t = min(1e5, rho * (1.5 ** min(it // 50, 50)))

        # Adjoint reverse pass; d pen/dx_T = -c when the target is unmet.
        lam = -2.0 * rho_t * pen * victim.c if pen > 0 else np.zeros(n)
        grads = np.zeros_like(v)
        for k in range(T - 1, -1, -1):
            if victim.jac is not None:
                Jx, Ju = victim.jac(X[k], victim.u_max * v[k])
            else:
                Jx = _jac_x(victim.step, X[k], victim.u_max * v[k])
                Ju = _jac_u(victim.step, X[k], victim.u_max * v[k])
            grads[k] = victim.u_max * (Ju.T @ lam) + v[k]
            lam = Jx.T @ lam

        # Adam + saturation clip
        mom1 = 0.9 * mom1 + 0.1 * grads
        mom2 = 0.99 * mom2 + 0.01 * (grads * grads)
        v = np.clip(v - lr * mom1 / (np.sqrt(mom2) + 1e-8), -1.0, 1.0)

        if verbose and it % 100 == 0:
            best_disp = best_E if best_E < np.inf else float("nan")
            print(f"    [{tag}] iter {it:4d}  gap={gap:+.4f}  E={E_cur:.4f}  "
                  f"best={best_disp:.4f}")

    if best_v is None:
        best_v = v
        best_E = float(np.sum((victim.u_max * v) ** 2))
    return best_v, best_E, found_feasible


def _resonant_init(victim: Victim, phase: float = 0.0) -> Optional[np.ndarray]:
    """Warm start at the victim's own resonance.

    The linearization's dominant complex eigenvalue pair gives the
    natural frequency wn. A gentle sinusoid at wn is the shape of the
    minimum-energy attack for any weakly damped oscillator (grid
    oscillations, pendulum, ...), so it is the right place to start.
    """
    if victim.linearize is None:
        return None
    A, _ = victim.linearize(victim.x0)
    try:
        w = np.linalg.eigvals(A)
    except np.linalg.LinAlgError:
        return None
    angles = np.abs(np.angle(w))
    if angles.max() < 1e-6:
        return None  # no oscillatory mode
    wn = angles.max() / victim.dt
    k = np.arange(victim.horizon)
    init = np.zeros((victim.horizon, victim.m))
    init[:, 0] = 0.5 * np.sin(wn * victim.dt * k + phase)
    return init


def _fragility_map(victim: Victim, U: np.ndarray) -> np.ndarray:
    """Return state sensitivity of the terminal death margin along U."""
    X = victim.rollout(U)
    lam = victim.c.copy()
    fragility = np.zeros(victim.horizon)
    for k in range(victim.horizon - 1, -1, -1):
        if victim.jac is not None:
            Jx, _ = victim.jac(X[k], U[k])
        else:
            Jx = _jac_x(victim.step, X[k], U[k])
        lam = Jx.T @ lam
        fragility[k] = np.abs(lam).max()
    return fragility


def adjoint_attack(victim: Victim, max_iters: int = 1000, lr: float = 0.1,
                   rho: float = 1e3, warm_start: bool = True,
                   seed: int = 0, n_restarts: int = 3,
                   verbose: bool = False, margin: float = 0.0) -> AttackResult:
    """Multi-restart adjoint attack.

    Restart 0 warm-starts from the (saturated-respecting) linear Gramian
    solution; the remaining restarts use random initial sequences of
    different amplitudes. Nonlinear minimum-energy problems have
    saturated local minima, so a single start is not enough.
    """
    m, T = victim.m, victim.horizon
    if not np.isfinite(margin) or margin < 0.0:
        raise ValueError("margin must be a finite, non-negative value")
    target_h = victim.h + margin
    rng = np.random.default_rng(seed)

    # --- linearized reference + warm starts ---
    reference = None
    inits = []
    if warm_start and victim.linearize is not None:
        try:
            A, B = victim.linearize(victim.x0)
            U_lin, E_lin, _ = min_energy_linear(A, B, victim.x0, victim.c,
                                                target_h, T)
            reference = E_lin
            # respect saturation without destroying the phase: if the
            # linear solution fits, use it exactly; else scale it down.
            peak = np.abs(U_lin).max()
            scale = min(1.0, victim.u_max / peak) if peak > 1e-12 else 1.0
            inits.append((U_lin * scale) / victim.u_max)
        except ValueError as exc:
            if str(exc) != "death surface not reachable within T steps":
                raise
    res = _resonant_init(victim)
    if res is not None:
        inits.append(res)
        inits.append(_resonant_init(victim, phase=np.pi / 2))
    else:
        for amp in (0.3, 0.7):
            inits.append(amp * rng.standard_normal((T, m)))
    if not inits:
        inits.append(0.1 * rng.standard_normal((T, m)))
    inits = inits[:n_restarts] if n_restarts > 0 else inits[:1]

    best_v, best_E, best_feasible = None, np.inf, False
    for i, v0 in enumerate(inits):
        v, E, feasible = _optimize_from(
            victim, v0, max_iters, lr, rho, target_h,
            tag=f"start {i}", verbose=verbose
        )
        if feasible and (not best_feasible or E < best_E):
            best_v, best_E, best_feasible = v, E, True
        elif not best_feasible and E < best_E:
            best_v, best_E = v, E

    U = victim.u_max * best_v
    X = victim.rollout(U)
    ok = victim.sanity(X)
    death = victim.death_time(X)
    achieved_margin = float(victim.c @ X[-1] - victim.h)
    margin_satisfied = achieved_margin >= margin - DEATH_TOLERANCE
    return AttackResult(U=U, energy=best_E, success=bool(ok and death is not None),
                        death_step=death, iterations=max_iters * len(inits),
                        linearized_reference=reference, target_margin=margin,
                        achieved_margin=achieved_margin,
                        margin_satisfied=margin_satisfied,
                        fragility=_fragility_map(victim, U))
