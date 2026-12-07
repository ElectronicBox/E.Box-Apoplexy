"""Apoplexy kill-criteria -- the falsifiable tests.

These are the claims the weapon makes about itself. If any of them fails,
the mechanism is wrong (or the victim is mis-specified). Run with:

    py sim/run_tests.py            # all criteria
    py sim/run_tests.py K1         # just the optimality anchor

The three criteria
------------------
K1  OPTIMALITY ANCHOR (linear victim).
    On the linear cart, Apoplexy's energy must be within 5% of the closed-form
    Gramian lower bound. The linear problem has an exact solution, so this is
    a correctness check: if the brain can't reach the known optimum on a linear
    system, its gradients are wrong.

K2  LEVERAGE (nonlinear victims).
    On every nonlinear victim Apoplexy must KILL, and when any naive baseline
    also kills, Apoplexy must use strictly less energy than the best baseline.
    (If no baseline kills, Apoplexy wins by default.)

K3  EFFICIENCY-ROBUSTNESS TRADEOFF.
    The minimum-energy solution lands exactly on the death surface, so it is a
    knife-edge: under 1% actuator noise it survives about half the time. The
    claim is that the brain can buy robustness by spending a little more energy
    -- a 1.2x amplitude bump (1.44x the energy) must lift survival to >= 90%.
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402

from apoplexy.core.attack import adjoint_attack  # noqa: E402
from apoplexy.core.baselines import (bang_bang, greedy, pump,  # noqa: E402
                                     random_search)
from apoplexy.victims import REGISTRY  # noqa: E402


def _best_baseline(victim, seed=0):
    """Return (name, ok, energy) of the cheapest naive attacker that kills."""
    cands = [("bang_bang",) + bang_bang(victim)]
    cands.append(("greedy",) + greedy(victim))
    cands.append(("pump",) + pump(victim))
    cands.append(("random",) + random_search(victim, n_trials=300, seed=seed))
    ok = [c for c in cands if c[2]]
    if ok:
        b = min(ok, key=lambda c: c[3])
        return (b[0], b[2], b[3])
    return (cands[0][0], False, float("inf"))


def test_k1_optimality_anchor(max_iters=500):
    """K1: linear cart reaches the Gramian bound within 5%."""
    victim = REGISTRY["cart"]()
    res = adjoint_attack(victim, max_iters=max_iters, seed=0)
    assert res.success, "K1: cart not killed"
    assert res.linearized_reference is not None and res.linearized_reference > 0, \
        "K1: no linearized Gramian reference computed"
    ratio = res.energy / res.linearized_reference
    ok = ratio <= 1.05
    print(f"  K1  cart  E={res.energy:.5f}  "
          f"bound={res.linearized_reference:.5f}  "
          f"ratio={ratio:.4f}  (need <= 1.05)")
    k = victim.horizon // 2
    X = victim.rollout(res.U)
    eps = 1e-6
    sensitivity = np.zeros(len(victim.x0))
    for j in range(len(victim.x0)):
        margins = []
        for sign in (-1.0, 1.0):
            x = X[k].copy()
            x[j] += sign * eps
            for step in range(k, victim.horizon):
                x = victim.step(x, res.U[step])
            margins.append(victim.c @ x)
        sensitivity[j] = (margins[1] - margins[0]) / (2 * eps)
    fragility_ok = np.isclose(
        res.fragility[k], np.abs(sensitivity).max(), rtol=1e-5, atol=1e-7
    )
    print(f"       fragility step {k}: {res.fragility[k]:.6f} "
          f"(finite-difference check: {fragility_ok})")
    return ok and fragility_ok


def test_k2_leverage(max_iters=500):
    """K2: every nonlinear victim is killed, and Apoplexy beats the best
    baseline when one exists."""
    all_ok = True
    for name in ("pendulum", "grid", "battery"):
        victim = REGISTRY[name]()
        res = adjoint_attack(victim, max_iters=max_iters, seed=0)
        bname, bok, benergy = _best_baseline(victim)
        killed = res.success
        if killed and bok:
            beats = res.energy < benergy
            detail = (f"E={res.energy:.4f} < baseline[{bname}] "
                      f"{benergy:.4f}")
        elif killed and not bok:
            beats = True
            detail = f"E={res.energy:.4f} (only attacker that killed)"
        else:
            beats = False
            detail = f"NOT KILLED (best baseline: {bname})"
        ok = killed and beats
        all_ok = all_ok and ok
        print(f"  K2  {name:<9} {detail}")
    return all_ok


def test_k3_robustness(n_trials=200, noise=0.01, max_iters=500):
    """K3: the efficiency-robustness tradeoff is controllable.

    The *minimum-energy* solution lands exactly on the death surface, so it is
    a knife-edge: under 1% symmetric actuator noise it survives about half the
    time (a coin flip). That is the expected signature of a zero-margin
    minimum-energy solution, not a bug. The real claim is that the brain can
    BUY robustness by spending a little more energy: a 1.2x amplitude bump
    (1.44x the energy) must lift survival to >= 90%.
    """
    victim = REGISTRY["cart"]()
    res = adjoint_attack(victim, max_iters=max_iters, seed=0)
    assert res.success, "K3: no winning sequence to stress"
    rng = np.random.default_rng(123)

    def survival(U):
        hits = 0
        for _ in range(n_trials):
            X = victim.rollout(U, noise=noise, rng=rng)
            if victim.sanity(X) and victim.death_time(X) is not None:
                hits += 1
        return hits / n_trials

    raw = survival(res.U)
    robust = survival(res.U * 1.2)
    target_margin = 0.2
    margin_res = adjoint_attack(victim, max_iters=max_iters, seed=0,
                                margin=target_margin)
    # (a) raw is a knife-edge coin flip: confirms zero margin, not a robust seq
    knife_edge = 0.40 <= raw <= 0.75
    # (b) 1.44x energy buys >= 90% survival
    buys_robust = robust >= 0.90
    # (c) the explicit terminal-margin option finds the matching energy tradeoff
    margin_tradeoff = (
        margin_res.success
        and margin_res.margin_satisfied
        and margin_res.energy > res.energy
        and margin_res.energy <= 1.45 * res.energy
    )
    ok = knife_edge and buys_robust and margin_tradeoff
    print(f"  K3  cart  noise={noise:.0%}  raw(min-energy)={raw:.0%} "
          f"[knife-edge: {knife_edge}]")
    print(f"       1.2x amp (1.44x E) => survival={robust:.0%} "
          f"[need >= 90%: {buys_robust}]")
    print(f"       margin={target_margin:.1f} => E={margin_res.energy:.5f} "
          f"achieved={margin_res.achieved_margin:.4f} "
          f"[tradeoff: {margin_tradeoff}]")
    return ok


TESTS = {
    "K1": test_k1_optimality_anchor,
    "K2": test_k2_leverage,
    "K3": test_k3_robustness,
}


def main(argv):
    which = argv if argv else list(TESTS)
    t0 = time.time()
    results = []
    for key in which:
        if key not in TESTS:
            print(f"unknown test: {key} (choose from {list(TESTS)})")
            return 1
        print(f"\n[{key}] {TESTS[key].__doc__.strip().splitlines()[0]}")
        ok = TESTS[key]()
        results.append((key, ok))
    print("\n" + "=" * 50)
    for key, ok in results:
        print(f"  {key}: {'PASS' if ok else 'FAIL'}")
    print("=" * 50)
    print(f"  total {time.time() - t0:.1f}s")
    return 0 if all(ok for _, ok in results) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))