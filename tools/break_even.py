#!/usr/bin/env python3
"""When does a spiking (event-driven) network use less energy than a conventional one?

Give the operation counts of your spiking network and the energy per operation of the chips.
Idle power is left out. All energies are in the same unit (picojoules here).

  python break_even.py --M 268800 --S 32000 --U 800 --D 38000 --es 23.6 --eu 81 --em 1.0

  M   multiply-accumulates of the conventional network for one input
  S   synaptic operations caused by spikes (those the chip really performs)
  U   neuron updates
  D   multiply-accumulates the spiking network still performs on real values
  es, eu, em   energy of a synaptic operation, a neuron update and a multiply-accumulate

Instead of M, S, U, D you may give the ratios --r (S/M), --u (U/M) and --d (D/M).
Without --em only the break-even energy e* is printed.

Check first that both networks reach the same quality, and compare against the best conventional
version of the network. A saving at lower quality is not a saving for the same task.
"""
import argparse


def break_even(r, u, d, es, eu):
    """Energy a conventional multiply-accumulate must exceed for the spiking side to use less."""
    if not 0 <= d < 1:
        raise ValueError("d = D/M must be at least 0 and below 1")
    return (r * es + u * eu) / (1 - d)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for n in ("M", "S", "U", "D", "r", "u", "d", "es", "eu", "em"):
        ap.add_argument("--" + n, type=float)
    a = ap.parse_args()
    if a.M is not None:
        if a.S is None or a.M <= 0:
            ap.error("with --M (positive) give --S, and --U and --D if not zero")
        r, u, d = a.S / a.M, (a.U or 0) / a.M, (a.D or 0) / a.M
    else:
        if a.r is None:
            ap.error("give either --M and --S, or --r")
        r, u, d = a.r, a.u or 0, a.d or 0
    if a.es is None or a.es <= 0:
        ap.error("give --es (positive)")
    if u and a.eu is None:
        ap.error("neuron updates are given, so give --eu (use 0 if es already includes them)")
    e = break_even(r, u, d, a.es, a.eu or 0)
    print(f"r = {r:.4g}   u = {u:.4g}   d = {d:.4g}")
    print(f"break-even energy e* = {e:.4g} per multiply-accumulate")
    if a.em is not None:
        w, rho = e / a.es, a.es / a.em
        side = "uses less energy" if w * rho < 1 else "does not use less energy"
        print(f"w = {w:.4g}   rho = {rho:.4g}   w*rho = {w * rho:.4g}")
        print(f"The spiking network {side} than the conventional one (idle power aside).")


if __name__ == "__main__":
    main()
