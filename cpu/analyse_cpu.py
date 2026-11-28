"""Tables and figure from the repeated processor timings (res_cpu_{vec,sc}_{0,1,2}.json).

Usage: python analyse_cpu.py --results DIR --out DIR
"""
import shutil, subprocess
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ARCHS = ("mlp", "cnn", "rnn", "lstm")
NAME = {"mlp": "MLP", "cnn": "CNN", "rnn": "RNN", "lstm": "LSTM"}
METHOD = {"converted": "converted", "rate": "trained, rate", "direct": "trained, direct"}
LIBS = ("vec", "sc")
REPS = (0, 1, 2)


def have_tex():
    """Typeset figure text with LaTeX only if LaTeX and the libertine fonts are installed."""
    return bool(shutil.which("latex") and shutil.which("kpsewhich")
                and subprocess.run(["kpsewhich", "libertine.sty"], capture_output=True).returncode == 0)


def mean(x):
    return float(np.mean(list(x)))


def load(d):
    R = {l: [json.load(open(os.path.join(d, f"res_cpu_{l}_{r}.json"))) for r in REPS] for l in LIBS}
    P = {l: [json.load(open(os.path.join(d, f"res_cpu_{l}_{r}_predictions.json"))) for r in REPS] for l in LIBS}
    return R, P


def key(n):
    w = n.get("width") if n["method"] == "small" else None
    return (n["arch"], n["seed"], n["method"], n["variant"], tuple(w) if isinstance(w, list) else w)


def collect(runs):
    """One record per network and variant: median time over the repeats."""
    out = {}
    for run in runs:
        for n in run["nets"]:
            k = key(n)
            out.setdefault(k, dict(n, all_ns=[]))["all_ns"].append(n["ns"])
    for n in out.values():
        n["ns"] = float(np.median(n["all_ns"]))
    return out


def summarise(R, P):
    S = {"rows": [], "libs": {}}
    nets = {l: collect(R[l]) for l in LIBS}
    for a in ARCHS:
        for m in ("converted", "rate", "direct"):
            first = nets["vec"].get((a, 0, m, "best", None))
            if first is None:
                continue
            row = dict(arch=a, method=m, T=[], acc=[], ann_acc=[], r=[], r_nz=[], r_all=[], u=[])
            for l in LIBS:
                row[l] = dict(same=[], equal=[], clocked=[], vs_dense=[], vs_float=[], eq_width=[], eq_acc=[],
                              rep_ratio=[])
            for s in (0, 1, 2):
                n = nets["vec"][(a, s, m, "best", None)]
                ann = nets["vec"][(a, s, "ann", "best", None)]
                row["T"].append(n["T"])
                row["acc"].append(n["acc"])
                row["ann_acc"].append(ann["acc"])
                row["r"].append(n["sops"] / ann["M"])
                row["r_nz"].append(n["sops"] / ann["sops"])          # against non-zero multiply-adds
                row["r_all"].append((n["sops"] + n["analog"]) / ann["M"])
                row["u"].append(n["updates"] / ann["M"])
                for l in LIBS:
                    n = nets[l][(a, s, m, "best", None)]
                    ann = nets[l][(a, s, "ann", "best", None)]
                    row[l]["same"].append(n["ns"] / ann["ns"])
                    row[l]["clocked"].append(nets[l][(a, s, m, "dense", None)]["ns"] / ann["ns"])
                    row[l]["vs_dense"].append(n["ns"] / nets[l][(a, s, "ann", "dense", None)]["ns"])
                    row[l]["vs_float"].append(n["ns"] / nets[l][(a, s, "ann", "float", None)]["ns"])
                    e = n["equal"]
                    if e["method"] == "ann":
                        c = ann
                    else:
                        w = tuple(e["width"]) if isinstance(e["width"], list) else e["width"]
                        c = nets[l][(a, s, "small", "best", w)]
                    row[l]["equal"].append(n["ns"] / c["ns"])
                    row[l]["eq_width"].append(e["width"])
                    row[l]["eq_acc"].append(c["acc"])
            # spread between the repeated runs of the same-shape ratio (mean over seeds)
            for l in LIBS:
                for run in R[l]:
                    d = {key(x): x for x in run["nets"]}
                    row[l]["rep_ratio"].append(mean(d[(a, s, m, "best", None)]["ns"] / d[(a, s, "ann", "best", None)]["ns"]
                                                    for s in (0, 1, 2)))
            S["rows"].append(row)
    for l in LIBS:
        L = {"arch": {}}
        for a in ARCHS:
            g = lambda v: mean(nets[l][(a, s, "ann", v, None)]["ns"] for s in (0, 1, 2))
            fits = [run["fit"][a] for run in R[l]]
            # price per synaptic operation over price per multiply-add, from the sweep fit
            rho = [f["b"] / (f["ann_ns"] / f["M"]) for f in fits]
            # break-even activity: where the sweep time ratio crosses 1
            star = {}
            for T in (1, 4):
                vals = []
                for run in R[l]:
                    pts = sorted((x["r"], x["ratio"]) for x in run["sweep"] if x["arch"] == a and x["T"] == T)
                    r_ = np.array([p[0] for p in pts]); q = np.array([p[1] for p in pts])
                    if q[0] >= 1:
                        vals.append(("none", float(r_[0])))
                    elif q.max() < 1:
                        vals.append(("all", float(r_[-1])))
                    else:
                        i = int(np.argmax(q >= 1))
                        w = (0 - np.log(q[i - 1])) / (np.log(q[i]) - np.log(q[i - 1]))
                        vals.append(("at", float(np.exp(np.log(r_[i - 1]) + w * (np.log(r_[i]) - np.log(r_[i - 1]))))))
                star[T] = vals
            L["arch"][a] = dict(ann_float=g("float"), ann_dense=g("dense"), ann_best=g("best"),
                                rho=[float(min(rho)), float(np.median(rho)), float(max(rho))], r_star=star,
                                fit_err=mean(f["mean_abs_err"] for f in fits))
        errs = []
        for run, pred in zip(R[l], P[l]):
            d = {key(x): x for x in run["nets"]}
            errs += [abs(q["pred_ns"] / d[(q["arch"], q["seed"], q["method"], "best", None)]["ns"] - 1) for q in pred]
        L["pred_median"], L["pred_max"], L["pred_n"] = float(np.median(errs)), float(max(errs)), len(errs)
        L["spread"] = float(np.median([(n["q75"] - n["q25"]) / n["ns"] for run in R[l] for n in run["nets"]]))
        # does the predicted side of 1 match the measured side?
        agree = total = 0
        for run, pred in zip(R[l], P[l]):
            d = {key(x): x for x in run["nets"]}
            for q in pred:
                ann = d[(q["arch"], q["seed"], "ann", "best", None)]["ns"]
                meas = d[(q["arch"], q["seed"], q["method"], "best", None)]["ns"]
                agree += (q["pred_ns"] < ann) == (meas < ann)
                total += 1
        L["side_agree"], L["side_total"] = int(agree), total
        S["libs"][l] = L
    return S


def f2(x):
    return f"{x:.2f}" if x < 9.95 else f"{x:.1f}"


def rng(v):
    return f"{f2(mean(v))} ({f2(min(v))}--{f2(max(v))})"


def tables(S, out):
    t = [r"\begin{tabular}{@{}llcrrrllll@{}}", r"\toprule",
         r" & & & \multicolumn{2}{c}{Test accuracy (\%)} & & \multicolumn{2}{c}{Vector instructions} & "
         r"\multicolumn{2}{c}{Scalar} \\",
         r"Pair & Spiking version & $T$ & non-spiking & spiking & $r$ & same shape & equal accuracy & same shape & "
         r"equal accuracy \\", r"\midrule"]
    prev = None
    for x in S["rows"]:
        if prev and prev != x["arch"]:
            t.append(r"\addlinespace")
        prev = x["arch"]
        T = sorted(set(x["T"]))
        T = str(T[0]) if len(T) == 1 else f"{T[0]}--{T[-1]}"
        t.append(f"{NAME[x['arch']]} & {METHOD[x['method']]} & {T} & {100 * mean(x['ann_acc']):.1f} & "
                 f"{100 * mean(x['acc']):.1f} & {mean(x['r']):.2f} & {rng(x['vec']['same'])} & {rng(x['vec']['equal'])} & "
                 f"{rng(x['sc']['same'])} & {rng(x['sc']['equal'])} \\\\")
    t += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(out, "tab_cpu.tex"), "w").write("\n".join(t) + "\n")

    us = lambda ns: f"{ns / 1000:.1f}" if ns < 100000 else f"{ns / 1000:.0f}"
    cols = [(l, a) for l in LIBS for a in ARCHS]
    direct = {x["arch"]: x for x in S["rows"] if x["method"] == "direct"}
    line = lambda label, vals: label + " & " + " & ".join(vals) + r" \\"
    head = lambda text: r"\multicolumn{9}{@{}l}{\emph{" + text + r"}}\\"
    t = [r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule",
         r" & \multicolumn{4}{c}{Vector instructions} & \multicolumn{4}{c}{Scalar} \\",
         r" & MLP & CNN & RNN & LSTM & MLP & CNN & RNN & LSTM \\", r"\midrule",
         head("Non-spiking network, microseconds per image")]
    kinds = (("32-bit floating point", "ann_float", "vs_float"), ("8-bit, every weight used", "ann_dense", "vs_dense"),
             ("8-bit, best routine per layer", "ann_best", "same"))
    for label, k, _ in kinds:
        t.append(line(label, [us(S["libs"][l]["arch"][a][k]) for l, a in cols]))
    t += [r"\midrule", head("Time of the spiking network (trained, direct) divided by the time of")]
    for label, k in (("32-bit floating-point network", "vs_float"), ("8-bit network, every weight used", "vs_dense"),
                     ("8-bit network, best routine per layer", "same")):
        t.append(line("the " + label, [f2(mean(direct[a][l][k])) for l, a in cols]))
    t.append(line("a narrower 8-bit network of equal accuracy", [f2(mean(direct[a][l]["equal"])) for l, a in cols]))
    t += [r"\midrule", head("The same spiking network with every weight visited, divided by the best 8-bit one")]
    t.append(line("clocked execution", [f2(mean(direct[a][l]["clocked"])) for l, a in cols]))
    t += [r"\midrule", head("From the runs with random spikes")]
    t.append(line(r"time ratio per operation $\rho$", [f"{S['libs'][l]['arch'][a]['rho'][1]:.1f}" for l, a in cols]))
    for T in (1, 4):
        row = []
        for l, a in cols:
            vals = S["libs"][l]["arch"][a]["r_star"][T]
            kinds_ = [k for k, _ in vals]
            if kinds_.count("at") >= 2:
                row.append(f"{np.median([v for k, v in vals if k == 'at']):.2f}")
            elif kinds_.count("none") >= 2:
                row.append("none")
            else:
                row.append("$>$" + f"{np.median([v for k, v in vals if k == 'all']):.2f}")
        t.append(line(f"break-even $r$, $T={T}$", row))
    t += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(out, "tab_cpu_base.tex"), "w").write("\n".join(t) + "\n")


def figure(R, S, out):
    plt.rcParams.update({"font.size": 7.5, "axes.linewidth": 0.5, "pdf.fonttype": 42, "text.usetex": have_tex(),
                         "text.latex.preamble": r"\usepackage{libertine}\usepackage[libertine]{newtxmath}"})
    col = {"mlp": "#0e5aa8", "cnn": "#e4701e", "rnn": "#00a888", "lstm": "#c2255c"}
    mk = {"mlp": "o", "cnn": "s", "rnn": "^", "lstm": "D"}
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.75), sharey=True)
    for ax, l, title in zip(axs, LIBS, ("Vector instructions (AVX-512)", "Scalar")):
        for a in ARCHS:
            curves = {}
            for run in R[l]:
                for x in run["sweep"]:
                    if x["arch"] == a:
                        curves.setdefault((x["T"], x["p"]), []).append((x["r"], x["ratio"]))
            for T, ls, lw in ((1, "-", 1.2), (4, (0, (3, 2)), 0.8)):
                pts = sorted((np.median([q[0] for q in v]), np.median([q[1] for q in v]))
                             for (t, p), v in curves.items() if t == T)
                ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col[a], lw=lw, ls=ls)
        for x in S["rows"]:
            a = x["arch"]
            filled = x["method"] != "converted"
            ax.plot(mean(x["r"]), mean(x[l]["same"]), mk[a], ms=5.2, mew=0.9, mec=col[a] if not filled else "white",
                    mfc=col[a] if filled else "white", zorder=4)
        ax.axhline(1, color="#222222", lw=0.8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(0.004, 5)
        ax.set_ylim(0.07, 30)
        ax.set_xticks([0.01, 0.1, 1], ["0.01", "0.1", "1"])
        ax.set_yticks([0.1, 0.3, 1, 3, 10], ["0.1", "0.3", "1", "3", "10"])
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(title, fontsize=7.8)
        ax.set_xlabel(r"synaptic operations per multiply-accumulate of the counterpart, $r$")
        ax.text(0.0047, 24, "above the line: spiking takes longer", fontsize=6.4, va="top")
        ax.text(4.6, 0.082, "below the line: spiking is faster", fontsize=6.4, va="bottom", ha="right")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axs[0].set_ylabel("time, spiking / conventional")
    H = [plt.Line2D([], [], color=col[a], marker=mk[a], ms=4.6, mec="white", lw=1.2, label=NAME[a]) for a in ARCHS]
    H += [plt.Line2D([], [], color="#555555", lw=1.2, label="random spikes, $T=1$"),
          plt.Line2D([], [], color="#555555", lw=0.8, ls=(0, (3, 2)), label="random spikes, $T=4$"),
          plt.Line2D([], [], ls="", marker="o", color="#555555", ms=4.6, label="trained network"),
          plt.Line2D([], [], ls="", marker="o", mfc="white", mec="#555555", ms=4.6, label="converted network")]
    fig.legend(handles=H, ncol=8, frameon=False, loc="upper center", fontsize=6.4, handletextpad=0.4,
               columnspacing=0.9, handlelength=1.6)
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.91))
    fig.savefig(os.path.join(out, "fig_cpu.pdf"))
    fig.savefig(os.path.join(out, "fig_cpu.png"), dpi=220)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    R, P = load(a.results)
    S = summarise(R, P)
    tables(S, a.out)
    figure(R, S, a.out)
    json.dump(S, open(os.path.join(a.out, "summary_cpu.json"), "w"), indent=1)
    for x in S["rows"]:
        print(x["arch"], x["method"], "r %.3f r_nz %.3f acc %.3f/%.3f" % (mean(x["r"]), mean(x["r_nz"]), mean(x["acc"]), mean(x["ann_acc"])))
        for l in LIBS:
            y = x[l]
            print("   %-3s same %s  equal %s  clocked %.2f  reps %s widths %s eqacc %s" % (
                l, rng(y["same"]), rng(y["equal"]), mean(y["clocked"]), [round(v, 2) for v in y["rep_ratio"]],
                y["eq_width"], [round(v, 3) for v in y["eq_acc"]]))
    for l in LIBS:
        L = S["libs"][l]
        print(l, "pred median %.3f max %.3f n %d side %d/%d spread %.3f" % (
            L["pred_median"], L["pred_max"], L["pred_n"], L["side_agree"], L["side_total"], L["spread"]))
        for a in ARCHS:
            print("  ", a, json.dumps(L["arch"][a]))


if __name__ == "__main__":
    main()
