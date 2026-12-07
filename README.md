<div align="center">

```
    _    ____   ___  _     _____  _     __ __   __
   / \  |  _ \ / _ \| |   | ___|| |    \ \ / /  / /
  / _ \ | |_) | | | | |   | |_  | |     \ V /  / /
 / ___ \|  __/| |_| | |___|  _| | |___  | |  / /
/_/   \_\_|    \___/|_____|_|   |_____| |_| /_/
```

### ⚡ The minimum-energy destruction calculator ⚡

**Given a victim system and its death surface, compute the cheapest input
sequence that crosses it — with a provable optimality certificate for linear
systems and a nonlinear adjoint search for everything else.**

[![Python](https://img.shields.io/badge/python-3.10%2B-blue?style=for-the-badge&logo=python&logoColor=white)]()
[![NumPy](https://img.shields.io/badge/dependency-numpy%20only-4d77cf?style=for-the-badge&logo=numpy&logoColor=white)]()
[![Tests](https://img.shields.io/badge/self--tests-K1%20K2%20K3%20PASS-brightgreen?style=for-the-badge)](#the-falsifiable-kill-criteria)
[![Dependencies](https://img.shields.io/badge/deps-1-orange?style=for-the-badge)]()

*One file of requirements. Zero dependencies beyond NumPy. Pure simulation.*

</div>

---

> **Apoplexy** treats destruction as an *optimal control* problem. Instead of
> asking *"how do I break this?"* it asks *"what is the cheapest possible input
> that lands the system on its death surface?"*
>
> For linear systems the **controllability Gramian** gives the exact minimum
> — a proof that no cheaper input exists. For nonlinear systems the **adjoint
> optimizer** hunts for a low-energy solution and reports the linearized
> Gramian as a reference, not as a bound.

The intellectual core is the **adjoint fragility map**: by running the
*reverse* (adjoint) dynamics, Apoplexy computes, for every time step, exactly
how sensitive the final death-margin is to the state at that step. It tells
you **where and when the victim is weakest** — the step at which one unit of
energy does the most killing.

---

## 🧠 How it works

A victim is a discrete-time system `x_{k+1} = f(x_k, u_k)` with a **linear
death surface** `cᵀx ≥ h`. Crossing the surface is "death" — loss of
synchronism, thermal runaway, the pendulum falling, the cart leaving the
track.

1. **Closed-form optimum (linear victims).** For `x_{k+1} = Ax + Bu`, the
   problem `min ‖u‖²  s.t.  cᵀx_T ≥ h` has an exact solution via the
   controllability Gramian:
   `E_min = (h − cᵀAᵀx₀)² / (cᵀW_c c)`. No input of length T can do it cheaper.
   On a nonlinear victim the same computation at `x0` is only a *comparison
   reference* — not generally a lower bound.

2. **Adjoint shooting (nonlinear victims).** No closed form exists, so
   Apoplexy runs gradient descent on the input sequence with the gradient
   computed by the **adjoint method**:
   - roll forward with a candidate input;
   - run the adjoint `λ_k = (∂f/∂x)ᵀ λ_{k+1}` backwards, seeded at the death
     margin;
   - the reverse pass gives the exact loss gradient; a second adjoint seeded
     by `c` yields the terminal-margin sensitivity map at each state step;
   - Adam descent (with input saturation) drives the sequence to a minimum.

3. **Multi-restart + physics-informed warm starts.** Nonlinear minimum-energy
   problems are full of saturated local minima. Restart 0 warm-starts from the
   (saturation-respecting) linear Gramian solution; other restarts use
   **resonant sinusoids** at different phases of an oscillatory mode from the
   linearization. The best killing sequence across restarts wins.

4. **Naive-attacker baselines.** The result is compared against what an
   engineer would try first: `bang_bang` (full power, best fixed direction),
   `greedy` (one-step lookahead), `pump` (push in the direction of motion,
   like a child on a swing), and `random_search`.

---

## 💀 The victims

| Victim | System | Death surface | Notes |
|---|---|---|---|
| **cart** | linear double integrator | `‖x‖ ≥ 1 m` | the **exact anchor** — closed-form optimum |
| **pendulum** | nonlinear, symplectic Euler | `‖θ‖ ≥ 0.9π` | weakly-damped oscillator that falls over |
| **grid** | 2-generator swing equations | `‖Δδ‖ ≥ π` | loss of synchronism → blackout; multi-body, coupled |
| **battery** | thermal-runaway ODE | `T ≥ 330 K` | stiff, self-heating |
| **rtx4090** | lumped GPU thermal model | `T_die ≥ 90 °C` | hotspot-protection shutdown; leakage feedback |

---

## 🚀 Install & usage

Requires **Python 3.10+** and **NumPy**. That's it.

```bash
pip install -r requirements.txt

py sim/run_attack.py                 # attack all victims
py sim/run_attack.py grid            # attack one victim
py sim/run_attack.py battery -v      # verbose brain (per-100-iter progress)
py sim/run_attack.py cart --iters 2000
py sim/run_attack.py cart --margin 0.2  # target 0.2 extra terminal margin
```

`--margin` adds a deterministic terminal constraint `cᵀx_T ≥ h + margin` and
reports whether the returned trajectory met it. A positive margin is a useful
robustness proxy, not a guarantee under actuator noise.

Every run prints a report like:

```
==============================================================
  VICTIM      : cart (linear double integrator)
  DEATH       : cart leaves the track (|x| >= 1 m)
--------------------------------------------------------------
  APOPLEXY    : KILLED   energy = 0.4688   death @ step 40
  LINEAR REF  : 0.4688   (exact for the linear cart)
  FRAGILITY   : peak sensitivity @ step 0
  BASELINE    : random  killed   energy = 9.4080
  LEVERAGE    : 20.0674x cheaper than best naive attack
==============================================================
```

---

## 🧪 The falsifiable kill-criteria

The weapon makes three claims about itself. If any fails, the mechanism (or
the victim) is wrong:

```bash
py sim/run_tests.py            # all three
py sim/run_tests.py K1         # just the optimality anchor
```

- **K1 — Optimality anchor (linear).** On the linear cart, Apoplexy's energy
  must land within 5% of the closed-form Gramian bound. The linear problem has
  an exact solution, so this is a *correctness* check: if the brain can't hit
  the known optimum on a linear system, its gradients are wrong.
- **K2 — Leverage (nonlinear).** On every nonlinear victim Apoplexy must KILL,
  and whenever any naive baseline also kills, Apoplexy must use **strictly
  less** energy than the best baseline.
- **K3 — Efficiency ↔ robustness tradeoff.** The minimum-energy solution is a
  knife-edge — it lands exactly on the surface, so 1% actuator noise makes
  survival a coin flip (the signature of a zero-margin solution). The claim:
  the brain can **buy robustness by spending a little more energy** — a 1.2×
  amplitude bump (1.44× energy) must lift survival to ≥ 90%.

### Current results — all PASS ✅

| Criterion | Result |
|---|---|
| K1 optimality | cart E = 0.46882 = bound (ratio **1.0000**) |
| K2 leverage | pendulum 791.8 < pump 1128 · grid 159.2 (only killer) · battery 932.2 < greedy 1164 |
| K3 tradeoff | raw 54% (knife-edge) → 1.44×E gives **100%** at 1% noise; margin 0.2 costs 1.44×E |

---

## 📁 Project layout

```
apoplexy/
  brain.py              # run() orchestrator, Report, format_report
  core/
    victim.py           # Victim dataclass + rollout + death detection
    linear.py           # controllability Gramian + closed-form min energy
    attack.py           # adjoint shooting, multi-restart, resonant init
    baselines.py        # bang_bang, greedy, pump, random_search
  victims/
    cart.py             # linear double integrator (exact anchor)
    pendulum.py         # stable hanging pendulum, symplectic Euler
    grid.py             # 2-generator swing equations (loss of sync)
    battery.py          # thermal runaway ODE
    rtx4090.py          # lumped GPU die thermal model (hotspot shutdown)
sim/
  run_attack.py         # CLI entry point
  run_tests.py          # the falsifiable kill-criteria (K1/K2/K3)
```

### Adding a victim

A victim is a `Victim` dataclass with a `step(x, u) -> x_next` function, a
death direction `c`, threshold `h`, actuator limit `u_max`, horizon, and an
optional `linearize(x) -> (A, B)` (for the bound + warm start) and an optional
`jac(x, u) -> (Jx, Ju)` (analytic Jacobian; makes the adjoint pass ~10× faster
than finite differences). Register the `make()` factory in
`apoplexy/victims/__init__.py:REGISTRY`.

---

<div align="center">

*Pure simulation and optimal-control research. No real systems were harmed.*

</div>