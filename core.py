"""Combine the activity of matched network pairs with published chip energy figures.

Reads res_vision_<seed>.json, res_converted_val.json and res_lang_<seed>.json from --results and
writes LaTeX tables, figures and a summary (summary.json) to --out.

Also reads res_lean_<seed>.json (lean.py) for the comparison of pruned networks.

Usage: python core.py --results . --out out
"""
import shutil, subprocess
import argparse, glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Published energy figures in picojoules. Sources and caveats are given in the paper.
#   sop: energy per synaptic operation, upd: energy per neuron update (0 if the figure already
#   includes it or if none is published, in which case the result is a lower bound).
CHIPS = {
    "Tianjic":   {"sop": 1000 / 649, "upd": 0.0},   # 649 GSOPS/W, spiking mode, peak
    "Loihi":     {"sop": 23.6, "upd": 81.0},        # Davies et al. 2018, simulation, 0.75 V
    "TrueNorth": {"sop": 26.0, "upd": 0.0},         # total per synaptic operation, 0.775 V
    "SpiNNaker": {"sop": 11300.0, "upd": 0.0},      # incremental per synaptic event, measured
}
ACCEL_MAC = (0.4, 1.0)      # pJ per multiply-accumulate, peak ratings of recent accelerators
TIANJIC_OP = 1000 / 1278    # pJ per conventional operation; a multiply-accumulate may be one or two

MARGIN_PP = 0.01


def have_tex():
    """Typeset figure text with LaTeX only if LaTeX and the libertine fonts are installed."""
    return bool(shutil.which("latex") and shutil.which("kpsewhich")
                and subprocess.run(["kpsewhich", "libertine.sty"], capture_output=True).returncode == 0)


def mean(v):
    return float(np.mean(v))


def estar(S, U, M):
    return {c: (S * p["sop"] + U * p["upd"]) / M for c, p in CHIPS.items()}


def vision(path):
    files = sorted(glob.glob(os.path.join(path, "res_vision_?.json")))
    cval = json.load(open(os.path.join(path, "res_converted_val.json")))
    runs = [json.load(open(f)) for f in files]
    for res in runs:
        for r in res["runs"]:
            if r["model"] == "converted":
                r["val"] = [c["val"] for c in cval if c["seed"] == res["seed"] and c["arch"] == r["arch"]
                            and c["T"] == r["T"]][0]
    rows, sweeps = [], []
    for arch in ("mlp", "cnn"):
        anns = [[r for r in res["runs"] if r["arch"] == arch and r["model"] == "ann"][0] for res in runs]
        for method in ("converted", "rate", "direct"):
            per = []
            for res, ann in zip(runs, anns):
                cand = [r for r in res["runs"] if r["arch"] == arch and
                        (r["model"] == "converted" if method == "converted" else r.get("coding") == method)]
                cand.sort(key=lambda r: r["T"])
                ok = [r for r in cand if r["val"] >= ann["val"] - MARGIN_PP - 1e-9]
                best = ok[0] if ok else max(cand, key=lambda r: r["val"])
                S, D = best["sops"], best["analog_macs"]
                per.append({"seed": res["seed"], "T": best["T"], "met": bool(ok), "acc": best["acc"],
                            "r": S / ann["dense_macs"], "r_nz": S / ann["nonzero_macs"], "d": D / ann["dense_macs"],
                            "u": best["updates"] / ann["dense_macs"], "rate": best["rate"] if "rate" in best else best["spikes"],
                            "e": estar(S, best["updates"], ann["dense_macs"] - D),
                            "e_alt": estar(S + D, best["updates"], ann["dense_macs"]),
                            "e_nz": estar(S, best["updates"], ann["nonzero_macs"])})
                for r in cand:
                    S = r["sops"] + r["analog_macs"]
                    sweeps.append({"arch": arch, "method": method, "seed": res["seed"], "T": r["T"], "acc": r["acc"],
                                   "r": S / ann["dense_macs"]})
            rows.append({"arch": arch, "method": method,
                         "M": mean([a["dense_macs"] for a in anns]), "M_nz": mean([a["nonzero_macs"] for a in anns]),
                         "ann": mean([a["acc"] for a in anns]), "per": per})
    return rows, sweeps


def language(path):
    files = sorted(glob.glob(os.path.join(path, "res_lang_?.json")))
    runs = [json.load(open(f)) for f in files]
    for res in runs:
        # the spiking Transformer runs with the final settings are kept in separate files
        extra = os.path.join(path, f"res_stf_{res['seed']}.json")
        res["runs"] = [r for r in res["runs"] if not r["model"].startswith("stf")]
        if os.path.exists(extra):
            res["runs"] += json.load(open(extra))["runs"]
    pairs = [("lstm", "slstm", "LSTM"), ("rnn", "rsnn", "RNN"), ("tf", "stf1", "Transformer"),
             ("tf", "stf2", "Transformer"), ("tf", "stf4", "Transformer")]
    rows = []
    for a, s, arch in pairs:
        per = []
        for res in runs:
            by = {r["model"]: r for r in res["runs"]}
            if a not in by or s not in by:
                continue
            A, B = by[a], by[s]
            S = B["sops"] + B["attn_sops"]
            per.append({"seed": res["seed"], "T": int(s[3:]) if s.startswith("stf") else 1,
                        "ann": A["bpc"], "acc": B["bpc"], "M": A["dense_macs"], "S": S, "U": B["updates"],
                        "attn": B["attn_sops"], "rate": B["rate"], "r": S / A["dense_macs"],
                        "u": B["updates"] / A["dense_macs"], "d": 0.0, "e": estar(S, B["updates"], A["dense_macs"]),
                        "e_alt": estar(S, B["updates"], A["dense_macs"])})
        if per:
            rows.append({"arch": arch, "method": s, "per": per})
    return rows


def agg(row, key):
    return mean([p[key] for p in row["per"]])


def aggd(row, key, chip):
    return mean([p[key][chip] for p in row["per"]])


def lean(path, v):
    """Pruned, zero-skipping, 8-bit versions of both sides (lean.py), image pairs only."""
    rows = []
    runs = {s: json.load(open(os.path.join(path, f"res_lean_{s}.json"))) for s in (0, 1, 2)}
    for x in v:
        per = []
        for s, rr in runs.items():
            pick = lambda method: [r for r in rr if r["arch"] == x["arch"] and r["method"] == method and r["lean"]][0]
            a, b = pick("ann"), pick(x["method"])
            dense = [p for p in x["per"] if p["seed"] == s][0]
            per.append({"seed": s, "p_ann": a["p"], "p_snn": b["p"], "T": b["T"], "ann": a["acc8"], "acc": b["acc8"],
                        "dense": dense["r"], "ratio": b["work"] / a["work"], "u": b["updates"] / a["work"],
                        "twin_share": a["work"] / x["M"],
                        "e": {c: (b["work"] * q["sop"] + b["updates"] * q["upd"]) / a["work"]
                              for c, q in CHIPS.items()}})
        rows.append({"arch": x["arch"], "method": x["method"], "per": per})
    return rows


def lean_table(rows, out):
    def pct(row, k):
        v = sorted({p[k] for p in row["per"]})
        f = lambda z: f"{100 * z:.0f}"
        return f(v[0]) if len(v) == 1 else f(v[0]) + "--" + f(v[-1])

    t = [r"\begin{tabular}{@{}llccrrrrr@{}}", r"\toprule",
         r" & & \multicolumn{2}{c}{Weights removed (\%)} & \multicolumn{2}{c}{Test accuracy (\%)} & "
         r"\multicolumn{1}{c}{Op. ratio} & \multicolumn{2}{c}{$e^{*}$ (pJ)} \\",
         r"Pair & Spiking version & conv. & spiking & conv. & spiking & pruned &  Tianjic & Loihi \\", r"\midrule"]
    for x in rows:
        t.append(f"{ARCH[x['arch']]} & {NAMES[x['method']]} & {pct(x, 'p_ann')} & {pct(x, 'p_snn')} & "
                 f"{100 * agg(x, 'ann'):.1f} & {100 * agg(x, 'acc'):.1f} & {agg(x, 'ratio'):.2f} & "
                 f"{num(aggd(x, 'e', 'Tianjic'))} & {num(aggd(x, 'e', 'Loihi'))} \\\\")
    t += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(out, "tab_lean.tex"), "w").write("\n".join(t) + "\n")


def num(x):
    if x >= 100000:
        return f"{x / 1000:,.0f}\\,nJ"
    if x >= 1000:
        return f"{x / 1000:.1f}\\,nJ"
    if x >= 100:
        return f"{x:.0f}"
    if x >= 10:
        return f"{x:.1f}"
    return f"{x:.2f}"


def trange(row):
    t = sorted({p["T"] for p in row["per"]})
    s = str(t[0]) if len(t) == 1 else f"{t[0]}--{t[-1]}"
    return s + ("" if all(p.get("met", True) for p in row["per"]) else "$^{*}$")


NAMES = {"converted": "converted", "rate": "trained, rate", "direct": "trained, direct",
         "slstm": "hybrid spiking LSTM", "rsnn": "recurrent LIF", "stf1": "spiking", "stf2": "spiking", "stf4": "spiking"}
ARCH = {"mlp": "MLP", "cnn": "CNN"}


def row_pairs(path):
    """The recurrent pairs that read each digit row by row, from analyse_cpu.py (8-bit networks)."""
    if not path:
        return []
    out = []
    for x in json.load(open(path))["rows"]:
        if x["arch"] in ("rnn", "lstm"):
            M = 1.0                                      # counts are already per multiply-accumulate
            per = [{"T": 1, "r": r, "d": ra - r, "u": u, "acc": acc, "ann": ann,
                    "e": estar(r * M, u * M, M * (1 - (ra - r))), "e_alt": estar(ra * M, u * M, M)}
                   for r, ra, u, acc, ann in zip(x["r"], x["r_all"], x["u"], x["acc"], x["ann_acc"])]
            out.append({"arch": x["arch"].upper(), "per": per, "ann": mean(x["ann_acc"])})
    return out


def tables(v, l, out, rows=()):
    a = [r"\begin{tabular}{@{}llrrrrrr@{}}", r"\toprule",
         r"Pair & Spiking version & $T$ & conv. & spiking & $r$ & $d$ & $u$ \\", r"\midrule",
         r"\multicolumn{8}{@{}l}{\emph{Images, matched: test accuracy in per cent}}\\"]
    for x in v:
        a.append(f"{ARCH[x['arch']]} & {NAMES[x['method']]} & {trange(x)} & {100 * x['ann']:.1f} & "
                 f"{100 * agg(x, 'acc'):.1f} & {agg(x, 'r'):.2f} & {agg(x, 'd'):.2f} & {agg(x, 'u'):.3f} \\\\")
    if rows:
        a.append(r"\midrule")
        a.append(r"\multicolumn{8}{@{}l}{\emph{Digits row by row, not matched: test accuracy in per cent}}\\")
        for x in rows:
            a.append(f"{x['arch']} & trained, direct & 1 & {100 * x['ann']:.1f} & {100 * agg(x, 'acc'):.1f} & "
                     f"{agg(x, 'r'):.2f} & {agg(x, 'd'):.2f} & {agg(x, 'u'):.3f} \\\\")
    a.append(r"\midrule")
    a.append(r"\multicolumn{8}{@{}l}{\emph{Text, not matched: test bits per character, lower is better}}\\")
    for x in l:
        T = x["per"][0]["T"]
        a.append(f"{x['arch']} & {NAMES[x['method']]} & {T} & {agg(x, 'ann'):.2f} & {agg(x, 'acc'):.2f} & "
                 f"{agg(x, 'r'):.2f} & {agg(x, 'd'):.2f} & {agg(x, 'u'):.3f} \\\\")
    a += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(out, "tab_activity.tex"), "w").write("\n".join(a) + "\n")

    b = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
         r"Spiking network ($T$) & $r$ & $d$ & Tianjic & Loihi & TrueNorth & SpiNNaker \\", r"\midrule",
         r"\multicolumn{7}{@{}l}{\emph{Matched pairs}}\\"]
    for x in v + l:
        if x in v:
            name = f"{ARCH[x['arch']]}, {NAMES[x['method']]} ({trange(x)})"
        else:
            T = x["per"][0]["T"]
            name = {"slstm": "Hybrid spiking LSTM", "rsnn": "Recurrent LIF"}.get(x["method"], "Spiking Transformer") + f" ({T})"
            if x["method"] != "rsnn":              # needs operations these chips do not offer directly
                name += r"$^{\dagger}$"
        b.append(name + f" & {agg(x, 'r'):.2f} & {agg(x, 'd'):.2f} & " + " & ".join(num(aggd(x, "e", c)) for c in CHIPS) + r" \\")
        if x is v[-1]:
            b.append(r"\midrule")
            b.append(r"\multicolumn{7}{@{}l}{\emph{Quality not matched: operation counts only, for illustration}}\\")
            for y in rows:
                name = ("Hybrid spiking LSTM" if y["arch"] == "LSTM" else y["arch"]) + ", digits by row (1)" + (r"$^{\dagger}$" if y["arch"] == "LSTM" else "")
                b.append(name + f" & {agg(y, 'r'):.2f} & {agg(y, 'd'):.2f} & " + " & ".join(num(aggd(y, "e", c)) for c in CHIPS) + r" \\")
            if rows:
                b.append(r"\midrule")
    b += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(out, "tab_breakeven.tex"), "w").write("\n".join(b) + "\n")


def figures(v, l, sweeps, out):
    plt.rcParams.update({"font.size": 7.5, "axes.linewidth": 0.5, "pdf.fonttype": 42,
                         "text.usetex": have_tex(), "text.latex.preamble": r"\usepackage{libertine}\usepackage[libertine]{newtxmath}"})
    # figure: work ratio against price ratio; event-driven work wins below the line w * rho = 1
    pairs = [(x, "o") for x in v if all(p["met"] for p in x["per"])] + [(x, "s") for x in l]
    assumed = lambda x: x["method"] not in ("converted", "rate", "direct", "rsnn")   # LSTM and Transformer
    lo, hi = ACCEL_MAC
    tj = CHIPS["Tianjic"]["sop"]
    groups = [  # chip, label, price ratio from lowest to highest, colour
        ("Tianjic", "Tianjic, both modes (peak ratings)", (tj / (2 * TIANJIC_OP), tj / TIANJIC_OP), "#0e5aa8"),
        ("Loihi", "Loihi (simulated) against accelerators (peak)", (CHIPS["Loihi"]["sop"] / hi, CHIPS["Loihi"]["sop"] / lo), "#e4701e"),
        ("SpiNNaker", "SpiNNaker (measured) against accelerators (peak)",
         (CHIPS["SpiNNaker"]["sop"] / hi, CHIPS["SpiNNaker"]["sop"] / lo), "#c2255c"),
    ]
    fig, ax = plt.subplots(figsize=(3.35, 3.15))
    ax.set_xscale("log")
    ax.set_yscale("log")
    xs = np.array([0.1, 3.0])
    ax.fill_between(xs, 0.3, 1 / xs, color="#e3e3e3", lw=0)
    ax.plot(xs, 1 / xs, color="#333333", lw=0.8)
    for chip, label, (y0, y1), col in groups:
        for x, mk in pairs:
            w = mean([(p["r"] + p["u"] * CHIPS[chip]["upd"] / CHIPS[chip]["sop"]) / (1 - p["d"]) for p in x["per"]])
            ax.plot([w, w], [y0, y1], color=col, lw=0.9, solid_capstyle="butt")
            if assumed(x):
                ax.plot(w, np.sqrt(y0 * y1), mk, mfc="white", mec=col, ms=3.4, mew=0.8)
            else:
                ax.plot(w, np.sqrt(y0 * y1), mk, color=col, ms=3.6, mec="white", mew=0.4)
    ax.text(2.9, 2.6e2, "above the line:\nuses more than dense", ha="right", va="center", fontsize=6.5)
    ax.text(0.62, 0.40, "below the line: uses less", ha="left", va="center", fontsize=6.5)
    handles = [plt.Line2D([], [], ls="", marker=m, color="#555555", ms=3.8, label=t)
               for m, t in (("o", "image pair"), ("s", "text pair"))]
    handles.append(plt.Line2D([], [], ls="", marker="s", mfc="white", mec="#555555", ms=3.6, mew=0.8,
                              label="assumed mapping"))
    chips = [plt.Line2D([], [], color=col, lw=1.6, label=label) for _, label, _, col in groups]
    first = ax.legend(handles=chips, ncol=1, frameon=False, loc="lower left", bbox_to_anchor=(-0.02, 1.07),
                      fontsize=6.3, handlelength=1.4, borderaxespad=0, labelspacing=0.25)
    ax.add_artist(first)
    ax.legend(handles=handles, ncol=3, frameon=False, loc="lower left", bbox_to_anchor=(-0.02, 1.0), fontsize=6.3,
              handletextpad=0.1, columnspacing=0.8, borderaxespad=0)
    ax.set_xlim(0.1, 3.0)
    ax.set_ylim(0.3, 8e4)
    ax.set_xticks([0.1, 0.2, 0.5, 1, 2], ["0.1", "0.2", "0.5", "1", "2"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel(r"operation ratio $w$ (event operations per dense operation)")
    ax.set_ylabel(r"energy ratio $\rho$ (event operation / dense operation)")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(pad=0.3)
    first.set_in_layout(True)
    fig.savefig(os.path.join(out, "fig_phase.pdf"), bbox_inches="tight", pad_inches=0.02,
                bbox_extra_artists=(first,))
    fig.savefig(os.path.join(out, "fig_phase.png"), dpi=300, bbox_inches="tight", pad_inches=0.02,
                bbox_extra_artists=(first,))
    plt.close(fig)

    # figure 2: synaptic work grows with the number of timesteps
    fig, axs = plt.subplots(1, 2, figsize=(3.35, 1.95), sharey=True)
    st = {"converted": ("#0e5aa8", "o", "converted"), "rate": ("#e4701e", "s", "trained, rate"),
          "direct": ("#00a888", "^", "trained, direct")}
    for ax, arch in zip(axs, ("mlp", "cnn")):
        for m, (col, mk, lab) in st.items():
            Ts = sorted({s["T"] for s in sweeps if s["arch"] == arch and s["method"] == m})
            ys = [mean([s["r"] for s in sweeps if s["arch"] == arch and s["method"] == m and s["T"] == T]) for T in Ts]
            ax.plot(Ts, ys, marker=mk, color=col, ms=3.2, lw=1.1, label=lab)
        for y, t in ((0.51, "Tianjic"), (0.032, "Loihi")):
            ax.axhline(y, color="#444444", lw=0.6, ls=(0, (4, 3)))
            if arch == "mlp":
                ax.text(128, y * 1.12, t, ha="right", va="bottom", fontsize=6.2)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks([1, 4, 16, 64], ["1", "4", "16", "64"])
        ax.set_title(ARCH[arch], fontsize=7.5)
        ax.set_xlabel("timesteps $T$")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axs[0].set_ylabel("synaptic operations per multiply-add, $r$")
    axs[0].set_ylim(0.02, 14)
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, ncol=3, frameon=False, loc="upper center", fontsize=6.6, handletextpad=0.3, columnspacing=0.9)
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.9))
    fig.savefig(os.path.join(out, "fig_timesteps.pdf"))
    fig.savefig(os.path.join(out, "fig_timesteps.png"), dpi=220)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cpu", help="summary_cpu.json written by cpu/analyse_cpu.py")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    v, sweeps = vision(a.results)
    l = language(a.results)
    rows = row_pairs(a.cpu)
    tables(v, l, a.out, rows)
    for y in rows:
        print("row pair", y["arch"], "r", round(agg(y, "r"), 3), "u", round(agg(y, "u"), 4),
              {c: round(aggd(y, "e", c), 2) for c in CHIPS})
    # lean.py reads summary.json, so on a first run the pruning results do not exist yet
    ln = []
    if all(os.path.exists(os.path.join(a.results, f"res_lean_{s}.json")) for s in (0, 1, 2)):
        ln = lean(a.results, v)
        lean_table(ln, a.out)
    for x in ln:
        print("lean", x["arch"], x["method"], "twin_share", round(agg(x, "twin_share"), 4), "ratio", round(agg(x, "ratio"), 3),
              [round(p["ratio"], 2) for p in x["per"]], "acc", round(agg(x, "ann"), 4), round(agg(x, "acc"), 4),
              {c: round(aggd(x, "e", c), 2) for c in CHIPS})
    figures(v, l, sweeps, a.out)
    json.dump({"vision": v, "language": l, "sweeps": sweeps, "lean": ln}, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    for x in v + l:
        T = sorted({p["T"] for p in x["per"]})
        met = [p.get("met", True) for p in x["per"]]
        print(f"{x['arch']:11s} {x['method']:9s} T={T} met={met} ann={agg(x, 'ann') if x in l else x['ann']:.3f} "
              f"snn={agg(x, 'acc'):.3f} [{min(p['acc'] for p in x['per']):.3f},{max(p['acc'] for p in x['per']):.3f}] "
              f"r={agg(x, 'r'):.3f} [{min(p['r'] for p in x['per']):.3f},{max(p['r'] for p in x['per']):.3f}] u={agg(x, 'u'):.4f} "
              + " ".join(f"{c}={aggd(x, 'e', c):.3g}" for c in CHIPS)
              + (" | nz " + " ".join(f"{aggd(x, 'e_nz', c):.3g}" for c in CHIPS) + f" r_nz={agg(x, 'r_nz'):.2f}" if x in v else ""))


if __name__ == "__main__":
    main()
