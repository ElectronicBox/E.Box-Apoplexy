"""Apoplexy trigger.

Usage:
    py sim/run_attack.py                # attack all victims
    py sim/run_attack.py grid           # attack one victim
    py sim/run_attack.py battery -v     # verbose brain
"""
import argparse
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from apoplexy import format_report, run
from apoplexy.victims import REGISTRY


def main():
    ap = argparse.ArgumentParser(description="Apoplexy: minimum-energy destruction calculator")
    ap.add_argument("victim", nargs="?", default="all",
                    help=f"victim name ({'|'.join(REGISTRY)}) or 'all'")
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--margin", type=float, default=0.0,
                    help="extra terminal death-margin target (default: 0)")
    args = ap.parse_args()
    if not math.isfinite(args.margin) or args.margin < 0.0:
        ap.error("--margin must be a finite, non-negative value")

    names = list(REGISTRY) if args.victim == "all" else [args.victim]
    for name in names:
        if name not in REGISTRY:
            print(f"unknown victim: {name} (choose from {list(REGISTRY)})")
            return 1
        victim = REGISTRY[name]()
        print(f"\n[APOPLEXY] targeting: {victim.name}")
        rep = run(victim, max_iters=args.iters, verbose=args.verbose,
                  margin=args.margin)
        print(format_report(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
