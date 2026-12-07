"""Apoplexy: the minimum-energy destruction calculator.

Given a victim system and its death surface, Apoplexy computes the
cheapest input sequence that kills it, proves the lower bound, and
compares against the naive attacks an engineer would try first.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .core.attack import adjoint_attack
from .core.baselines import bang_bang, greedy, pump, random_search
from .core.victim import Victim


@dataclass
class Report:
    victim: str
    death_desc: str
    apoplexy_ok: bool
    apoplexy_energy: float
    apoplexy_death_step: Optional[int]
    linearized_reference: Optional[float]
    reference_ratio: float      # apoplexy_energy / linearized_reference
    fragility_peak_step: int
    baseline: str
    baseline_ok: bool
    baseline_energy: float
    leverage: float             # baseline_energy / apoplexy_energy
    target_margin: float
    achieved_margin: float
    margin_satisfied: bool


def run(victim: Victim, max_iters: int = 1000, seed: int = 0,
        verbose: bool = False, margin: float = 0.0) -> Report:
    # 1. the brain: adjoint minimum-energy attack
    res = adjoint_attack(victim, max_iters=max_iters, seed=seed,
                         verbose=verbose, margin=margin)

    # 2. baselines: best naive attacker
    cands = [("bang_bang",) + bang_bang(victim)]
    cands.append(("greedy",) + greedy(victim))
    cands.append(("pump",) + pump(victim))
    cands.append(("random",) + random_search(victim, n_trials=300, seed=seed))
    ok_cands = [c for c in cands if c[2]]
    if ok_cands:
        bname, _, _, benergy = min(ok_cands, key=lambda c: c[3])
    else:
        bname, _, _, benergy = (cands[0][0], None, False, np.inf)

    reference = res.linearized_reference
    ratio = res.energy / reference if reference is not None and reference > 0 \
        else float("nan")
    peak = int(np.argmax(res.fragility)) if res.fragility.size else 0
    lev = benergy / res.energy if res.success and benergy < np.inf else float("nan")

    return Report(
        victim=victim.name,
        death_desc=victim.death_desc,
        apoplexy_ok=res.success,
        apoplexy_energy=res.energy,
        apoplexy_death_step=res.death_step,
        linearized_reference=reference,
        reference_ratio=ratio,
        fragility_peak_step=peak,
        baseline=bname,
        baseline_ok=benergy < np.inf,
        baseline_energy=benergy,
        leverage=lev,
        target_margin=res.target_margin,
        achieved_margin=res.achieved_margin,
        margin_satisfied=res.margin_satisfied,
    )


def format_report(r: Report) -> str:
    def f(x, fmt="{:.4f}"):
        return fmt.format(x) if x == x else "n/a"

    # The x0-linearized Gramian is exact only for linear dynamics; it is not
    # a global lower bound for nonlinear victims.
    if r.reference_ratio == r.reference_ratio:  # not nan
        if abs(r.reference_ratio - 1.0) < 1e-6:
            reference_note = "matches the reference (exact only for linear dynamics)"
        elif r.reference_ratio < 1.0:
            reference_note = (
                f"{(1.0 - r.reference_ratio) * 100:.1f}% below the reference "
                "(not a nonlinear lower bound)"
            )
        else:
            reference_note = (
                f"{(r.reference_ratio - 1.0) * 100:.1f}% above the reference "
                "(not a nonlinear lower bound)"
            )
    else:
        reference_note = "unavailable"
    reference_value = (r.linearized_reference
                       if r.linearized_reference is not None else float("nan"))
    reference_line = f"  LINEAR REF  : {f(reference_value)}   ({reference_note})"

    # --- leverage line
    if r.apoplexy_ok and not r.baseline_ok:
        lev_line = "  LEVERAGE    : INF  -- the only attacker that killed"
    elif r.leverage == r.leverage:  # not nan
        if r.leverage >= 1.0:
            lev_line = f"  LEVERAGE    : {f(r.leverage)}x cheaper than best naive attack"
        else:
            lev_line = f"  LEVERAGE    : {f(1.0 / r.leverage)}x MORE expensive than best naive attack"
    else:
        lev_line = "  LEVERAGE    : n/a"

    lines = [
        "=" * 62,
        f"  VICTIM      : {r.victim}",
        f"  DEATH       : {r.death_desc}",
        "-" * 62,
        f"  APOPLEXY    : {'KILLED' if r.apoplexy_ok else 'FAILED'}   "
        f"energy = {f(r.apoplexy_energy)}   "
        f"death @ step {r.apoplexy_death_step}",
        reference_line,
        f"  FRAGILITY   : peak sensitivity @ step {r.fragility_peak_step}",
        f"  BASELINE    : {r.baseline}  {'killed' if r.baseline_ok else 'failed'}   "
        f"energy = {f(r.baseline_energy)}",
        lev_line,
    ]
    if r.target_margin > 0.0:
        margin_status = "met" if r.margin_satisfied else "NOT met"
        lines.append(
            f"  MARGIN      : target {f(r.target_margin)}  "
            f"achieved {f(r.achieved_margin)}  ({margin_status})"
        )
    lines.append("=" * 62)
    return "\n".join(lines)
