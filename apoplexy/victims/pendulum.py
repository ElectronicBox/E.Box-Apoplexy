"""Victim 2: nonlinear pendulum on a cart (stable, hanging).

x = [theta, omega],  theta'' = -(g/L) sin(theta) + u/L.
Death: |theta| reaches 0.9*pi (pushed over its mount).
The pendulum is self-stable: the cheapest kill is a phase-timed
resonant push, not max power.
"""
import numpy as np
from ..core.victim import Victim

G, L, DT = 9.81, 1.0, 0.02


def _step(x, u):
    th, om = x
    u = float(u[0])
    a = -(G / L) * np.sin(th) + u / L
    om = om + DT * a          # semi-implicit (symplectic) Euler
    return np.array([th + DT * om, om])


def _lin(x):
    th = x[0]
    a = (G / L) * np.cos(th)
    A = np.array([[1.0 - a * DT * DT, DT], [-a * DT, 1.0]])
    B = np.array([[DT * DT], [DT]])
    return A, B


def _jac(x, u):
    th = x[0]
    a = (G / L) * np.cos(th)
    Jx = np.array([[1.0 - a * DT * DT, DT], [-a * DT, 1.0]])
    Ju = np.array([[DT * DT], [DT]])
    return Jx, Ju


def make() -> Victim:
    return Victim(
        name="pendulum (nonlinear)",
        step=_step,
        x0=np.array([0.1, 0.0]),
        c=np.array([1.0, 0.0]),
        h=0.9 * np.pi,
        u_max=2.0,
        dt=DT,
        horizon=300,
        m=1,
        death_desc="pendulum falls (|theta| >= 0.9*pi)",
        linearize=_lin,
        jac=_jac,
        x_limit=20.0,
    )
