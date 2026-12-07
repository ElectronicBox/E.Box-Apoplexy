"""Victim 4: battery cell thermal runaway.

x = [T] (K).  dT/dt = (Q0*exp(k*(T-T0)) - h_c*(T-Tamb)) / C + u.
Death: T >= Tcrit (runaway is irreversible beyond this point).
Nonlinear exponential self-heating: the cheapest kill is a short,
well-timed heat pulse -- not continuous heating.
"""
import numpy as np
from ..core.victim import Victim

DT = 0.05
T0, K, HC, C, TAMB, Q0 = 298.0, 0.06, 0.02, 1.0, 295.0, 0.05
TCRIT = 330.0


def _step(x, u):
    T = x[0]
    u = float(u[0])
    q = Q0 * np.exp(K * (T - T0)) - HC * (T - TAMB)
    return np.array([T + DT * (q / C + u)])


def _lin(x):
    T = x[0]
    a = DT * (Q0 * K * np.exp(K * (T - T0)) - HC) / C
    b = DT / C
    A = np.array([[1.0 + a]])
    B = np.array([[b]])
    return A, B


def _jac(x, u):
    T = x[0]
    Jx = np.array([[1.0 + DT * (Q0 * K * np.exp(K * (T - T0)) - HC) / C]])
    Ju = np.array([[DT / C]])
    return Jx, Ju


def make() -> Victim:
    return Victim(
        name="battery cell (thermal runaway)",
        step=_step,
        x0=np.array([305.0]),
        c=np.array([1.0]),
        h=TCRIT,
        u_max=2.0,
        dt=DT,
        horizon=400,
        m=1,
        death_desc="thermal runaway (T >= 330 K)",
        linearize=_lin,
        jac=_jac,
        x_limit=400.0,
    )
