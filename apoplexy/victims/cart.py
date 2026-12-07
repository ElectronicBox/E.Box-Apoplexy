"""Victim 1: LINEAR double integrator (cart on a track).

x = [position, velocity],  x' = A x + B u.
Death: |position| reaches 1.0 m (runs off the track).
This victim is fully linear, so the Gramian closed form is EXACT --
it is the optimality anchor for the whole weapon.
"""
import numpy as np
from ..core.victim import Victim

DT = 0.1
A = np.array([[1.0, DT], [0.0, 1.0]])
B = np.array([[0.5 * DT * DT], [DT]])


def make() -> Victim:
    return Victim(
        name="cart (linear double integrator)",
        step=lambda x, u: A @ x + B @ u,
        x0=np.array([0.0, 0.0]),
        c=np.array([1.0, 0.0]),
        h=1.0,
        u_max=1.0,
        dt=DT,
        horizon=40,
        m=1,
        death_desc="cart leaves the track (|x| >= 1 m)",
        linearize=lambda x: (A, B),
        jac=lambda x, u: (A, B),
        x_limit=5.0,
    )
