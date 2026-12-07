"""Victim 5: NVIDIA GeForce RTX 4090 thermal death (this machine's GPU).

x = [T_die] (deg C).  Lumped die+coldplate thermal model:

    C * dT/dt = P_idle + P_leak(T) + u - (T - T_amb) / R

with a temperature-dependent leakage power (hotter silicon leaks more,
mild positive feedback -> runaway flavor):

    P_leak(T) = 60 * exp((T - 70) / 25)

Death: T_die >= 90 deg C -- the AD102 hotspot-protection / thermal
shutdown territory.  The attacker's input u is injected parasitic heat
in watts (a malicious load / cranked power limit), saturated at
u_max = 450 W (~TDP scale).

Scale notes (rough but grounded in the real card):
  * TDP 450 W, idle ~28 W board power
  * cooler resistance ~0.18 deg C/W die-to-air at this scale
  * lumped thermal mass ~600 J/deg C (die + coldplate + nearby metal)
  * Tamb = 25 deg C room, x0 = 45 deg C warm-idle
"""
import numpy as np
from ..core.victim import Victim

DT = 1.0                       # 1 s steps
TAMB = 25.0
C_TH = 600.0                   # J/deg C
R_TH = 0.18                    # deg C/W
P_IDLE = 28.0
LEAK0, LEAK_TAU, LEAK_TREF = 60.0, 25.0, 70.0
TCRIT = 90.0                   # deg C, hotspot protection shutdown
U_MAX = 450.0                  # W of injected parasitic heat


def _leak(T):
    # clamp the exponent so wild exploratory temperatures can't overflow
    z = np.clip((T - LEAK_TREF) / LEAK_TAU, -20.0, 20.0)
    return LEAK0 * np.exp(z)


def _step(x, u):
    T = x[0]
    q = P_IDLE + _leak(T) + U_MAX * float(u[0]) - (T - TAMB) / R_TH
    return np.array([T + DT * q / C_TH])


def _lin(x):
    T = x[0]
    a = DT * (LEAK0 / LEAK_TAU * np.exp(np.clip((T - LEAK_TREF) / LEAK_TAU, -20.0, 20.0))
              - 1.0 / R_TH) / C_TH
    A = np.array([[1.0 + a]])
    B = np.array([[DT * U_MAX / C_TH]])
    return A, B


def _jac(x, u):
    T = x[0]
    Jx = np.array([[1.0 + DT * (LEAK0 / LEAK_TAU
                                * np.exp(np.clip((T - LEAK_TREF) / LEAK_TAU, -20.0, 20.0))
                                - 1.0 / R_TH) / C_TH]])
    Ju = np.array([[DT * U_MAX / C_TH]])
    return Jx, Ju


def make() -> Victim:
    return Victim(
        name="NVIDIA RTX 4090 (thermal shutdown)",
        step=_step,
        x0=np.array([45.0]),
        c=np.array([1.0]),
        h=TCRIT,
        u_max=1.0,
        dt=DT,
        horizon=300,
        m=1,
        death_desc="RTX 4090 hotspot protection (T_die >= 90 deg C)",
        linearize=_lin,
        jac=_jac,
        x_limit=300.0,
    )