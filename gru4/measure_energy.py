"""Measure processor energy for the comparison ladder of the recurrent text model.

  sudo python measure_energy.py --lib sc --out energy_sc.json

No result in the paper comes from this script. It adds the missing step, energy measured on both sides
at known quality, for one general-purpose processor. It says nothing about neuromorphic chips.

It needs Linux on an Intel or AMD processor that exposes RAPL counters under /sys/class/powercap
(reading them usually needs root), the built timing library (see README.txt), input.txt and the weights
in runs/. Run it on an idle machine on mains power, with other programs closed.

For one spiking setting and every seed, the same networks as in Figure 2 are run: the spiking network,
32-bit float, 8-bit and zero-skipping conventional networks of the same width, the smaller 8-bit network
and the delta network of equal quality. Each job is repeated for --seconds while the package energy
counter is read, in random order in every round, and idle power is sampled in every round.
Two energies per character are reported: total package energy, and energy above idle.
"""
import argparse, glob, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np

RUNGS = ("float", "int8", "skip", "small", "delta")


class Counter:
    """Sum of the package energy counters, in joules, with wrap-around handled."""

    def __init__(self, root):
        dirs = []
        for d in sorted(glob.glob(os.path.join(root, "intel-rapl:*"))):
            if os.path.basename(d).count(":") != 1:          # sub-domains are part of their package
                continue
            with open(os.path.join(d, "name")) as f:
                if f.read().startswith("package"):
                    dirs.append(d)
        if not dirs:
            raise SystemExit(f"No package energy counter under {root}. This machine cannot be used "
                             "(virtual machines and many cloud servers hide the counters).")
        self.dirs = dirs
        self.span = [self._int(d, "max_energy_range_uj") for d in dirs]
        try:
            self.last = [self._int(d, "energy_uj") for d in dirs]
        except PermissionError:
            raise SystemExit("The energy counters are not readable. Run with sudo.")
        self.total = 0.0

    @staticmethod
    def _int(d, name):
        with open(os.path.join(d, name)) as f:
            return int(f.read())

    def joules(self):
        now = [self._int(d, "energy_uj") for d in self.dirs]
        for new, old, span in zip(now, self.last, self.span):
            self.total += ((new - old) % (span + 1)) * 1e-6
        self.last = now
        return self.total


def measure(counter, work, seconds):
    """Call work() until at least `seconds` have passed. Returns (joules, seconds, calls)."""
    calls = 0
    e0, t0 = counter.joules(), time.perf_counter()
    while True:
        work()
        calls += 1
        t = time.perf_counter() - t0
        if t >= seconds:
            return counter.joules() - e0, t, calls


def jobs_for(row, seed, H, T):
    """The six networks of Figure 2 for one seed: (rung, file stem, variant)."""
    p = row["per"][seed]
    out = [("spiking", f"snn_H{H}_T{T}_s{seed}", "best")]
    for rung in RUNGS:
        c = p[rung]
        if c is None:
            continue
        if rung == "delta":
            out.append((rung, f"delta_H{c['H']}_th{c['theta']}_s{seed}", "best"))
        else:
            variant = {"float": "float", "int8": "dense"}.get(rung, "best")
            out.append((rung, f"ann_H{c['H']}_s{seed}", variant))
    return out


def summarise(records, idle_watts):
    """Spiking divided by each conventional version: per seed from medians over rounds, then the mean."""
    med = {}
    for r in records:
        med.setdefault((r["seed"], r["rung"]), []).append(r)
    med = {k: {f: float(np.median([x[f] for x in v])) for f in ("s_per_char", "J_per_char", "J_above_idle")}
           for k, v in med.items()}
    seeds = sorted({s for s, _ in med})
    table = {}
    for rung in RUNGS:
        if not all((s, rung) in med for s in seeds):
            continue
        table[rung] = {}
        for f in ("s_per_char", "J_per_char", "J_above_idle"):
            a = [med[(s, "spiking")][f] for s in seeds]
            b = [med[(s, rung)][f] for s in seeds]
            ok = all(x > 0 for x in a + b)          # energy above idle can be lost in the noise
            table[rung][f] = float(np.mean([x / y for x, y in zip(a, b)])) if ok else None
    return dict(idle_watts=float(np.median(idle_watts)), ratios=table)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", choices=["vec", "sc"], default="sc")
    ap.add_argument("--units", type=int, default=256)
    ap.add_argument("--timesteps", type=int, default=1)
    ap.add_argument("--runs", default=os.path.join(HERE, "runs"))
    ap.add_argument("--summary", default=os.path.join(HERE, "summary_gru.json"))
    ap.add_argument("--data", default=os.path.join(HERE, "input.txt"))
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--seconds", type=float, default=5.0, help="length of one measurement")
    ap.add_argument("--chars", type=int, default=3000, help="characters per call")
    ap.add_argument("--powercap", default="/sys/class/powercap")
    ap.add_argument("--out", default="energy.json")
    a = ap.parse_args()

    counter = Counter(a.powercap)          # fail early, before anything slow
    import torch
    import gru_bench as gb
    torch.set_num_threads(1)
    ladder = json.load(open(a.summary))["ladder"]
    row = next((r for r in ladder if (r["H"], r["T"]) == (a.units, a.timesteps)), None)
    if row is None:
        raise SystemExit("No such spiking setting in the summary.")
    wanted = [(s, *j) for s in range(len(row["per"])) for j in jobs_for(row, s, a.units, a.timesteps)]
    missing = sorted({n for _, _, n, _ in wanted if not os.path.exists(os.path.join(a.runs, n + ".pt"))})
    if missing:
        raise SystemExit("Missing weights (train them first, see README.txt): " + ", ".join(missing))

    (va, te), vocab = gb.texts(a.data)
    lib = gb.Lib(a.lib)
    os.sched_setaffinity(0, {0})
    modes = {"spiking": gb.SNN, "delta": gb.DELTA}
    models, jobs = {}, []
    for seed, rung, name, variant in wanted:
        if name not in models:
            models[name] = gb.prepare(os.path.join(a.runs, name + ".json"), a.runs, vocab)
        m = models[name]
        mode = modes.get(rung, gb.ANN)
        if variant == "best":
            kern = gb.choose(lib, m, mode, va[0])
        else:
            kern = [gb.DENSE] * 3
            mode = gb.FLOAT if variant == "float" else gb.ANN
        counted = lib.run(m, te[0], te[1], mode, kern, count=True)
        jobs.append(dict(seed=seed, rung=rung, name=name, m=m, mode=mode, kern=kern, bpc=counted["bpc"]))
    n = min(a.chars, te[1])

    rng = np.random.default_rng(0)
    records, idle = [], []
    for r in range(a.rounds):
        e, t, _ = measure(counter, lambda: time.sleep(0.05), a.seconds)
        idle.append(e / t)
        for i in rng.permutation(len(jobs)):
            q = jobs[i]
            e, t, calls = measure(counter, lambda: lib.run(q["m"], te[0], n, q["mode"], q["kern"]), a.seconds)
            chars = calls * n
            records.append(dict(round=r, seed=q["seed"], rung=q["rung"], name=q["name"], bpc=q["bpc"],
                                s_per_char=t / chars, J_per_char=e / chars,
                                J_above_idle=(e - idle[-1] * t) / chars))
        print(f"round {r + 1}/{a.rounds}, idle {idle[-1]:.2f} W", flush=True)

    res = summarise(records, idle)
    json.dump(dict(lib=a.lib, units=a.units, timesteps=a.timesteps, seconds=a.seconds, rounds=a.rounds,
                   idle_samples_W=idle, summary=res, records=records), open(a.out, "w"), indent=1)
    print(f"\nSpiking divided by each conventional version (below 1 favours spiking); idle {res['idle_watts']:.2f} W")
    print(f"{'version':8s} {'time':>6s} {'energy':>8s} {'above idle':>11s}")
    for rung, v in res["ratios"].items():
        cell = lambda x: "  n/a" if x is None else f"{x:.2f}"
        print(f"{rung:8s} {cell(v['s_per_char']):>6s} {cell(v['J_per_char']):>8s} {cell(v['J_above_idle']):>11s}")
    for rung in ("spiking",) + RUNGS:
        q = [x["bpc"] for x in jobs if x["rung"] == rung]
        if q:
            print(f"quality, {rung}: {np.mean(q):.3f} bits per character")


if __name__ == "__main__":
    main()
