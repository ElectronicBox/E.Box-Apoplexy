"""Victim 3: two-generator power grid (swing equations).

x = [d1, w1, d2, w2].  Actuator: small power injection on gen 1.
Death: |d1 - d2| >= pi  ->  loss of synchronism  ->  blackout.
This is the 'own the grid' victim: minimum-energy blackout.
"""
import numpy as np
from ..core.victim import Victim

DT = 0.02
P1, P2, PMAX, M, D = 0.3, 0.3, 1.0, 1.0, 0.1
DEQ = np.arcsin(P1 / PMAX)  # equilibrium angle difference


def _step(x, u):
    d1, w1, d2, w2 = x
    u = float(u[0])
    p = PMAX * np.sin(d1 - d2)
    a1 = (P1 + u - D * w1 - p) / M
    a2 = (P2 - D * w2 + p) / M
    return np.array([d1 + DT * w1, w1 + DT * a1,
                     d2 + DT * w2, w2 + DT * a2])


def _lin(x):
    d1, w1, d2, w2 = x
    s = PMAX * np.cos(d1 - d2)
    A = np.zeros((4, 4))
    A[0, 0] = 1.0
    A[2, 2] = 1.0
    A[0, 1] = DT
    A[2, 3] = DT
    A[1, 1] = 1.0 - DT * D / M
    A[1, 0] = -DT * s / M
    A[1, 2] = +DT * s / M
    A[3, 3] = 1.0 - DT * D / M
    A[3, 2] = -DT * s / M
    A[3, 0] = +DT * s / M
    B = np.array([[0.0], [DT / M], [0.0], [0.0]])
    return A, B


def _jac(x, u):
    d1, w1, d2, w2 = x
    s = PMAX * np.cos(d1 - d2)
    Jx = np.zeros((4, 4))
    Jx[0, 0] = 1.0
    Jx[2, 2] = 1.0
    Jx[0, 1] = DT
    Jx[2, 3] = DT
    Jx[1, 1] = 1.0 - DT * D / M
    Jx[1, 0] = -DT * s / M
    Jx[1, 2] = +DT * s / M
    Jx[3, 3] = 1.0 - DT * D / M
    Jx[3, 2] = -DT * s / M
    Jx[3, 0] = +DT * s / M
    Ju = np.array([[0.0], [DT / M], [0.0], [0.0]])
    return Jx, Ju


def make() -> Victim:
    x0 = np.array([DEQ / 2, 0.0, -DEQ / 2, 0.0])
    return Victim(
        name="2-generator power grid",
        step=_step,
        x0=x0,
        c=np.array([1.0, 0.0, -1.0, 0.0]),
        h=np.pi,
        u_max=1.0,
        dt=DT,
        horizon=300,
        m=1,
        death_desc="loss of synchronism (|d1-d2| >= pi) -> blackout",
        linearize=_lin,
        jac=_jac,
        x_limit=4.0 * np.pi,
    )
