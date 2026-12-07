"""Closed-form minimum-energy attack for LINEAR victims.

For  x_{k+1} = A x_k + B u_k,   x_T = A^T x_0 + M u,

    min  ||u||_2^2   s.t.   c^T x_T >= h

has the exact solution (minimum-energy control, controllability Gramian):

    E_min = (h - c^T A^T x_0)^2 / (c^T W_c c)
    u_k   = B^T (A^{T-1-k})^T W_c^{-1} c * (h - c^T A^T x_0) / (c^T W_c c)

This is the exact minimum for linear victims: no input sequence of length
T can cross the death surface with less energy. Applied to a nonlinear
victim's x0 linearization, it is only a comparison reference, not a bound.
"""
from __future__ import annotations

import numpy as np


def _powers(M: np.ndarray, T: int):
    """P[j] = M**j for j = 0..T."""
    P = [np.eye(M.shape[0])]
    for _ in range(T):
        P.append(P[-1] @ M)
    return P


def controllability_gramian(A: np.ndarray, B: np.ndarray, T: int) -> np.ndarray:
    P = _powers(A, T)
    BBt = B @ B.T
    W = np.zeros_like(A)
    for k in range(T):
        Ak = P[k]
        W += Ak @ BBt @ Ak.T
    return W


def min_energy_linear(A: np.ndarray, B: np.ndarray, x0: np.ndarray,
                      c: np.ndarray, h: float, T: int):
    """Returns (U, E, gap). U shape (T, m), E = min ||u||^2, gap = margin to close."""
    n, m = A.shape[0], B.shape[1]
    P = _powers(A, T)
    ATx0 = P[T] @ x0
    gap = h - c @ ATx0
    if gap <= 0.0:
        return np.zeros((T, m)), 0.0, gap
    W = controllability_gramian(A, B, T)
    denom = c @ (W @ c)
    if denom <= 1e-15:
        raise ValueError("death surface not reachable within T steps")
    lam = (gap / denom) * c
    U = np.zeros((T, m))
    for k in range(T):
        U[k] = B.T @ P[T - 1 - k].T @ lam
    E = gap * gap / denom
    return U, E, gap
