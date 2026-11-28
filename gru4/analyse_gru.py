"""Tables, figure and summary for the comparison of the versions of the recurrent network.

  python analyse_gru.py --runs runs --times . --out out

Reads runs/*.json (training results) and t_{vec,sc}_{0,1,2}.json (timings).
Selection for equal quality uses validation text only: among the candidates at least as accurate as
the spiking network of the same seed, the one needing the fewest operations on validation text.
Reported quality, operations and bytes are on test text.
"""
import shutil, subprocess
import argparse, glob, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "cpu"))
import numpy as np
import torch
import gru4

LIBS = ("vec", "sc")
SEEDS = (0, 1, 2)
CHIPS = {"Tianjic": (1.54, 0.0), "Loihi": (23.6, 81.0), "TrueNorth": (26.0, 0.0), "SpiNNaker": (11300.0, 0.0)}
ACCEL = (0.4, 1.0)


def have_tex():
    """Typeset figure text with LaTeX only if LaTeX and the libertine fonts are installed."""
    return bool(shutil.which("latex") and shutil.which("kpsewhich")
                and subprocess.run(["kpsewhich", "libertine.sty"], capture_output=True).returncode == 0)


def dense_ops(H, V):
    return gru4.E * 3 * H + 3 * H * H + H * V


@torch.no_grad()
def nonzero_ops(runs, r, data, V):
    """Multiply-accumulates left for the 8-bit conventional network when zero messages are skipped."""
    m = gru4.Net(V, r["H"], "ann")
    m.load_state_dict(torch.load(os.path.join(runs, r["name"] + ".pt"), weights_only=True))
    L, H = 500, r["H"]
    n = (len(data) - 1) // L
    x = data[: n * L].view(n, L)
    wi, wh = gru4.qrow(m.gru.weight_ih_l0), gru4.qrow(m.gru.weight_hh_l0)
    total = 0.0
    for xb in x.split(32):
        e = gru4.q8(torch.tanh(m.emb(xb)))
        gi = e @ wi.t() + m.gru.bias_ih_l0
        h, _, _ = gru4.loop_ann(gi, wh, m.gru.bias_hh_l0, torch.eye(H), torch.zeros(H), -1.0, True)
        nz_e = (e != 0).sum().item()
        nz_h = (h != 0).sum().item()
        nz_prev = (h[:, :-1] != 0).sum().item()
        total += nz_e * 3 * H + nz_prev * 3 * H + nz_h * V
    return total / x.numel()


def load(runs, times):
    R = {}
    for p in glob.glob(os.path.join(runs, "*.json")):
        r = json.load(open(p))
        R[r["name"]] = r
    T = {}
    for lib in LIBS:
        reps = [json.load(open(os.path.join(times, f"t_{lib}_{i}.json"))) for i in SEEDS]
        for rep in reps:
            for x in rep["rows"]:
                T.setdefault((lib, x["name"], x["variant"]), []).append(x)
    return R, T


def tm(T, lib, name, variant):
    """median time over the repeats, microseconds per character"""
    return float(np.median([x["ns"] for x in T[(lib, name, variant)]])) / 1000


def mean(v):
    v = list(v)
    return float(np.mean(v))


def rname(kind, H, s, T=None, th=None):
    if kind == "ann":
        return f"ann_H{H}_s{s}"
    if kind == "snn":
        return f"snn_H{H}_T{T}_s{s}"
    return f"delta_H{H}_th{th}_s{s}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(HERE, "runs"))
    ap.add_argument("--times", default=HERE)
    ap.add_argument("--data", default=os.path.join(HERE, "input.txt"))
    ap.add_argument("--out", default=os.path.join(HERE, "out"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(1)
    _, va, te, V = gru4.load(a.data)
    R, T = load(a.runs, a.times)
    widths = sorted({r["H"] for r in R.values() if r["kind"] == "ann"})
    snn_cfg = sorted({(r["H"], r["T"]) for r in R.values() if r["kind"] == "snn"}, key=lambda c: (-c[0], -c[1]))
    dl_cfg = sorted({(r["H"], r["theta"]) for r in R.values() if r["kind"] == "delta"}, key=lambda c: (-c[0], c[1]))

    # per-network record: quality, operations, bytes, time
    N = {}
    for name, r in R.items():
        H = r["H"]
        x = dict(kind=r["kind"], H=H, T=r["T"], theta=r["theta"], seed=r["seed"], params=r["params"],
                 val=r["val"]["bpc"], bpc=r["test"]["bpc"])
        if r["kind"] == "ann":
            x["ops_dense"] = dense_ops(H, V)
            x["ops"] = nonzero_ops(a.runs, r, te, V)
            x["val_ops"] = nonzero_ops(a.runs, r, va, V)
        else:
            x["ops"] = r["test"]["sops"]
            x["val_ops"] = r["val"]["sops"]
            if r["kind"] == "snn":
                x.update(updates=r["test"]["updates"], rate=r["test"]["rate_h"], rate_e=r["test"]["rate_e"])
            else:
                x.update(changes=(r["test"]["changes_x"] + r["test"]["changes_h"]),
                         share=r["test"]["share"])
        for lib in LIBS:
            x[lib] = {v: dict(us=tm(T, lib, name, v), bytes=T[(lib, name, v)][0]["bytes"],
                              kern=T[(lib, name, v)][0]["kern"])
                      for v in ("best", "dense", "float") if (lib, name, v) in T}
        N[name] = x

    def pick(kind, target):
        c = [x for x in N.values() if x["kind"] == kind and x["seed"] == target["seed"] and x["val"] <= target["val"]]
        return min(c, key=lambda x: x["val_ops"]) if c else None

    # the ladder: each spiking network against successively better conventional versions
    rungs = ["float", "int8", "skip", "small", "delta"]
    ladder = []
    for H, Ts in snn_cfg:
        per = []
        for s in SEEDS:
            x = N[rname("snn", H, s, T=Ts)]
            same = N.get(rname("ann", H, s))          # none was trained at 512 units
            small, dl = pick("ann", x), pick("delta", x)
            row = {}
            for key, other, var, ops in (("float", same, "float", "ops_dense"), ("int8", same, "dense", "ops_dense"),
                                         ("skip", same, "best", "ops"), ("small", small, "best", "ops"),
                                         ("delta", dl, "best", "ops")):
                if other is None:
                    row[key] = None
                    continue
                row[key] = dict(H=other["H"], theta=other["theta"], bpc=other["bpc"], val=other["val"],
                                ops=x["ops"] / other[ops],
                                **{f"time_{l}": x[l]["best"]["us"] / other[l][var]["us"] for l in LIBS},
                                **{f"bytes_{l}": x[l]["best"]["bytes"] / other[l][var]["bytes"] for l in LIBS})
            d = x["ops"] / dense_ops(H, V)
            row["r"] = d
            row["u"] = x["updates"] / dense_ops(H, V)
            row["estar"] = {c: d * e_s + row["u"] * e_u for c, (e_s, e_u) in CHIPS.items()}
            if small is not None:
                S, U = x["ops"], x["updates"]
                row["w_small"] = S / small["ops"]
                row["estar_small"] = {c: (S * e_s + U * e_u) / small["ops"] for c, (e_s, e_u) in CHIPS.items()}
            row["ops_delta_over_snn"] = dl["ops"] / x["ops"] if dl else None
            per.append(row)
        ladder.append(dict(H=H, T=Ts, per=per, bpc=mean(N[rname("snn", H, s, T=Ts)]["bpc"] for s in SEEDS)))

    # delta networks against the smallest conventional network of equal quality
    dsmall = []
    for H, th in dl_cfg:
        per = []
        for s in SEEDS:
            x = N[rname("delta", H, s, th=th)]
            row = {}
            for key, other, var, ops in (("int8", N[rname("ann", H, s)], "dense", "ops_dense"),
                                         ("small", pick("ann", x), "best", "ops")):
                if other is None:
                    row[key] = None
                    continue
                row[key] = dict(H=other["H"], ops=x["ops"] / other[ops],
                                **{f"time_{l}": x[l]["best"]["us"] / other[l][var]["us"] for l in LIBS},
                                **{f"bytes_{l}": x[l]["best"]["bytes"] / other[l][var]["bytes"] for l in LIBS})
            per.append(row)
        dsmall.append(dict(H=H, theta=th, per=per))

    # all configurations, means over seeds
    configs = []
    groups = [("float", "ann", H, None, None, "float") for H in widths[::-1]] + \
             [("int8", "ann", H, None, None, "dense") for H in widths[::-1]] + \
             [("skip", "ann", H, None, None, "best") for H in widths[::-1]] + \
             [("delta", "delta", H, None, th, "best") for H, th in dl_cfg] + \
             [("snn", "snn", H, Ts, None, "best") for H, Ts in snn_cfg]
    for version, kind, H, Ts, th, var in groups:
        xs = [N[rname(kind, H, s, T=Ts, th=th)] for s in SEEDS]
        c = dict(version=version, H=H, T=Ts, theta=th, params=xs[0]["params"],
                 bpc=mean(x["bpc"] for x in xs), bpc_lo=min(x["bpc"] for x in xs), bpc_hi=max(x["bpc"] for x in xs),
                 ops=mean(x["ops_dense"] if version in ("float", "int8") else x["ops"] for x in xs))
        for l in LIBS:
            c[f"us_{l}"] = mean(x[l][var]["us"] for x in xs)
            c[f"bytes_{l}"] = mean(x[l][var]["bytes"] for x in xs)
            c[f"kern_{l}"] = sorted({"/".join(x[l][var]["kern"]) for x in xs})
        if kind == "delta":
            c["share"] = mean(x["share"] for x in xs)
            c["us_dense_vec"] = mean(x["vec"]["dense"]["us"] for x in xs)
            c["us_dense_sc"] = mean(x["sc"]["dense"]["us"] for x in xs)
        if kind == "snn":
            c["rate"] = mean(x["rate"] for x in xs)
            c["rate_e"] = mean(x["rate_e"] for x in xs)
        configs.append(c)

    # spread of timings between repeats
    spread = [(x["q75"] - x["q25"]) / x["ns"] for v in T.values() for x in v]
    json.dump(dict(configs=configs, ladder=ladder, delta_small=dsmall,
                   iqr_median=float(np.median(spread)), iqr_p90=float(np.percentile(spread, 90)), nets=N),
              open(os.path.join(a.out, "summary_gru.json"), "w"), indent=1)
    tables(configs, ladder, dsmall, a.out)
    figure(configs, a.out)


def rng(v, fmt="{:.2f}"):
    return fmt.format(mean(v))


def tables(configs, ladder, dsmall, out):
    # ladder table
    t = [r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
         r" & & \multicolumn{5}{c}{Spiking GRU divided by:} \\",
         r" & & Float, & 8-bit, & 8-bit, & Smaller 8-bit, & Delta, \\",
         r"Spiking GRU & Measure & same width & same width & zeros skipped & equal quality & equal quality \\",
         r"\midrule"]
    for k, row in enumerate(ladder):
        for m, (lab, key) in enumerate((("Operations", "ops"), ("Weight bytes read", "bytes_vec"),
                                        ("Time, vector", "time_vec"), ("Time, scalar", "time_sc"))):
            cells = []
            for rung in ("float", "int8", "skip", "small", "delta"):
                v = [p[rung][key] for p in row["per"] if p[rung] is not None]
                if len(v) < len(row["per"]):
                    cells.append("--" if not v else f"{mean(v):.2f}$^{{{len(v)}}}$")
                else:
                    cells.append(f"{mean(v):.2f}")
            head = f"{row['H']} units, $T={row['T']}$" if m == 0 else (f"{row['bpc']:.3f} bits" if m == 1 else "")
            t.append(f"{head} & {lab} & " + " & ".join(cells) + r" \\")
        if k < len(ladder) - 1:
            t.append(r"\addlinespace")
    t += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(out, "tab_gru_ladder.tex"), "w").write("\n".join(t) + "\n")
    # all configurations
    t = [r"\begin{tabular}{@{}lrlrrrrr@{}}", r"\toprule",
         r" & & & Bits per & Operations & Weight bytes & \multicolumn{2}{c}{Time ($\mu$s per char.)} \\",
         r"Version & Units & Setting & character & (thousands) & read (kB) & vector & scalar \\", r"\midrule"]
    names = {"float": "Float, dense", "int8": "8-bit, dense", "skip": "8-bit, zeros skipped",
             "delta": "Delta", "snn": "Hybrid spiking"}
    last = None
    for c in configs:
        if c["version"] in ("float", "int8") and c["H"] not in (256, 128, 64):
            continue
        if last and c["version"] != last:
            t.append(r"\addlinespace")
        last = c["version"]
        setting = f"$\\theta={c['theta']}$" if c["theta"] is not None else (f"$T={c['T']}$" if c["T"] else "")
        t.append(f"{names[c['version']]} & {c['H']} & {setting} & {c['bpc']:.3f} & {c['ops'] / 1e3:.1f} & "
                 f"{c['bytes_vec'] / 1e3:.1f} & {c['us_vec']:.2f} & {c['us_sc']:.1f} \\\\")
    t += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(out, "tab_gru_all.tex"), "w").write("\n".join(t) + "\n")


def figure(configs, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7.5, "axes.linewidth": 0.5, "pdf.fonttype": 42, "text.usetex": have_tex(),
                         "text.latex.preamble": r"\usepackage{libertine}\usepackage[libertine]{newtxmath}"})
    st = {"float": ("#8a8a8a", "v", "float, dense"), "skip": ("#0e5aa8", "o", "8-bit, zeros skipped"),
          "delta": ("#00a888", "^", "delta"), "snn": ("#e4701e", "s", "hybrid spiking")}
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.55), sharey=True)
    for ax, key, lab in zip(axs, ("ops", "us_vec", "us_sc"),
                            ("operations per character", r"time per character, vector ($\mu$s)",
                             r"time per character, scalar ($\mu$s)")):
        for v, (col, mk, _) in st.items():
            pts = sorted((c[key], c["bpc"]) for c in configs if c["version"] == v)
            ax.plot([p[0] for p in pts], [p[1] for p in pts], ls="", marker=mk, color=col, ms=4.2, mec="white",
                    mew=0.5)
            front, best = [], 9e9
            for x, y in pts:
                if y < best:
                    front.append((x, y))
                    best = y
            ax.plot([p[0] for p in front], [p[1] for p in front], color=col, lw=1.0)
        ax.set_xscale("log")
        ticks = {"ops": [(1e4, r"$10^4$"), (3e4, r"$3\times10^4$"), (1e5, r"$10^5$"), (3e5, r"$3\times10^5$")],
                 "us_vec": [(0.3, "0.3"), (0.6, "0.6"), (1, "1"), (2, "2"), (4, "4"), (8, "8")],
                 "us_sc": [(2, "2"), (5, "5"), (10, "10"), (20, "20"), (50, "50"), (100, "100")]}[key]
        ax.set_xticks([t[0] for t in ticks], [t[1] for t in ticks])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel(lab)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axs[0].set_ylabel("test loss (bits per character)")
    H = [plt.Line2D([], [], color=c, marker=m, ms=4.2, mec="white", lw=1.0, label=t) for c, m, t in st.values()]
    fig.legend(handles=H, ncol=4, frameon=False, loc="upper center", fontsize=6.6, columnspacing=1.2)
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.92))
    fig.savefig(os.path.join(out, "fig_gru.pdf"))
    fig.savefig(os.path.join(out, "fig_gru.png"), dpi=220)


if __name__ == "__main__":
    main()
