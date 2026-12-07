"""Naive attackers -- the control baselines Apoplexy must beat.

Every baseline is a strategy an engineer would actually try first:
  bang_bang   : full power, best fixed direction, forever.
  greedy      : one-step lookahead, max power per step.
  random      : random search over saturated sequences.
"""
from __future__ import annotations

import numpy as np

from .victim import Victim


def _energy(U: np.ndarray) -> float:
    return float(np.sum(U ** 2))


def bang_bang(victim: Victim) -> tuple[np.ndarray, bool, float]:
    T, m = victim.horizon, victim.m
    x = victim.x0.copy()
    best_dir, best_gain = None, -np.inf
    for j in range(m):
        d = np.zeros(m); d[j] = 1.0
        gain = victim.c @ victim.step(x, victim.u_max * d)
        if gain > best_gain:
            best_gain, best_dir = gain, d
    U = np.tile(best_dir * victim.u_max, (T, 1))
    X = victim.rollout(U)
    dt = victim.death_time(X)
    return U, bool(victim.sanity(X) and dt is not None), _energy(U)


def greedy(victim: Victim) -> tuple[np.ndarray, bool, float]:
    T, m = victim.horizon, victim.m
    x = victim.x0.copy()
    U = np.zeros((T, m))
    for k in range(T):
        for j in range(m):
            up = np.zeros(m); up[j] = victim.u_max
            xu = victim.c @ victim.step(x, up)
            xd = victim.c @ victim.step(x, -up)
            U[k, j] = victim.u_max if xu >= xd else -victim.u_max
        x = victim.step(x, U[k])
        if victim.c @ x >= victim.h:
            break
    X = victim.rollout(U)
    dt = victim.death_time(X)
    return U, bool(victim.sanity(X) and dt is not None), _energy(U)


def pump(victim: Victim, omega_idx: int = 1) -> tuple[np.ndarray, bool, float]:
    """Push at max power in the direction of motion (u = u_max*sign(omega)).
    The natural 'pump it like a child on a swing' heuristic."""
    T, m = victim.horizon, victim.m
    x = victim.x0.copy()
    U = np.zeros((T, m))
    idx = omega_idx if len(x) > omega_idx else 0
    for k in range(T):
        s = x[idx]
        if abs(s) < 1e-9:
            s = 1.0  # nudge out of equilibrium
        U[k, 0] = victim.u_max * np.sign(s)
        x = victim.step(x, U[k])
        if victim.c @ x >= victim.h:
            break
    X = victim.rollout(U)
    dt = victim.death_time(X)
    return U, bool(victim.sanity(X) and dt is not None), _energy(U)


def random_search(victim: Victim, n_trials: int = 300, seed: int = 0):
    T, m = victim.horizon, victim.m
    rng = np.random.default_rng(seed)
    best = (None, False, np.inf)
    for _ in range(n_trials):
        U = rng.uniform(-victim.u_max, victim.u_max, size=(T, m))
        X = victim.rollout(U)
        dt = victim.death_time(X)
        ok = bool(victim.sanity(X) and dt is not None)
        if ok and _energy(U) < best[2]:
            best = (U, True, _energy(U))
    return best
