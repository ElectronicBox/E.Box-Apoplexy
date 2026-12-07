"""Victim system interface for Apoplexy.

A victim is a discrete-time system  x_{k+1} = f(x_k, u_k)
with a linear death surface  c^T x >= h.  When the death surface is
crossed, the victim is considered destroyed (loss of synchronism,
thermal runaway, fall, ...).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

DEATH_TOLERANCE = 1e-9


@dataclass
class Victim:
    name: str
    step: Callable[[np.ndarray, np.ndarray], np.ndarray]  # (x, u) -> x_next
    x0: np.ndarray
    c: np.ndarray          # death direction
    h: float               # death threshold
    u_max: float           # actuator saturation
    dt: float
    horizon: int           # T, attack horizon in steps
    m: int                 # input dimension
    death_desc: str
    linearize: Optional[Callable[[np.ndarray], tuple]] = None  # x -> (A, B)
    jac: Optional[Callable[[np.ndarray, np.ndarray], tuple]] = None  # (x,u) -> (Jx, Ju)
    x_limit: float = float("inf")  # |x| beyond which the sim is meaningless

    def rollout(self, U: np.ndarray, noise: float = 0.0,
                rng: Optional[np.random.Generator] = None) -> np.ndarray:
        """Simulate forward. U has shape (T, m). Returns X (T+1, n)."""
        n = len(self.x0)
        T = self.horizon
        X = np.empty((T + 1, n))
        x = np.asarray(self.x0, dtype=float).copy()
        X[0] = x
        for k in range(T):
            uk = U[k]
            if noise > 0 and rng is not None:
                uk = uk + noise * self.u_max * rng.standard_normal(self.m)
            x = self.step(x, uk)
            X[k + 1] = x
        return X

    def death_time(self, X: np.ndarray) -> Optional[int]:
        """First index k with c^T x_k >= h, else None."""
        idx = np.where(X @ self.c >= self.h - DEATH_TOLERANCE)[0]
        return int(idx[0]) if len(idx) else None

    def sanity(self, X: np.ndarray) -> bool:
        return bool(np.all(np.abs(X) <= self.x_limit))
