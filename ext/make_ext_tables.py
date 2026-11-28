"""Build the tables of the sections on other neurons, learning rules, activations and simulators.

  python make_ext_tables.py --out DIR      (writes DIR/tab_x_*.tex and prints the numbers used in the text)
"""
import argparse, glob, json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
def R(p):
    """Read a result file; fall back to the folders of saved results (../results, ../cpu/results)."""
    q = os.path.join(HERE, p)
    if not os.path.exists(q):
        head, name = os.path.split(p)
        if head in ("..", "../cpu"):
            q = os.path.join(HERE, head, "results", name)
    return json.load(open(q))
SEEDS = (0, 1, 2)
runs = lambda n: [R(f"runs/{n}_s{s}.json") for s in SEEDS]
mean = lambda xs: float(np.mean(list(xs)))


def write(out, name, spec, head, rows):
    t = [r"\begin{tabular}{@{}" + spec + r"@{}}", r"\toprule", *head, r"\midrule"]
    for r in rows:
        t.append(r if isinstance(r, str) else " & ".join(r) + r" \\")
    t += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(out, name), "w").write("\n".join(t) + "\n")
    print(f"\n== {name}")
    print("\n".join(t[len(head) + 3:-2]))


def row_table(out):
    main = [R(f"../cpu/res_row_rnn_{s}.json") for s in SEEDS]
    conv = [[x for x in m if not x["spiking"]][0] for m in main]
    old = [[x for x in m if x["spiking"]][0] for m in main]
    oldn = R("cpu/res_row_summary.json")["vec"]["fixed"]
    conv_test = mean(c["acc"] for c in conv)
    M = 2107392
    rows = [["Hyperbolic tangent (conventional)", "0.003", f"{100*mean(c['val'] for c in conv):.1f}",
             f"{100*conv_test:.1f}", "--", "--", "--"], r"\addlinespace"]
    gap = lambda a: f"{100*(conv_test-a):.1f}"
    rows.append(["LIF, decay 0.5 (Appendix~\\ref{sec:rows})", "0.003", f"{100*mean(c['val'] for c in old):.1f}",
                 f"{100*mean(c['acc'] for c in old):.1f}", gap(mean(c['acc'] for c in old)),
                 f"{oldn['sops']/1000:.0f}", f"{oldn['sops']/(28*256*256):.2f}"])
    for lab, key in (("LIF, decay 0.5", "row_lif"), ("LIF, learned decay and threshold", "row_learn"),
                     ("Adaptive threshold (ALIF)", "row_alif"), ("Izhikevich, local rule", "row_izh"),
                     ("LIF, decay 0.5, local rule", "row_eprop")):
        q = runs(key)
        a = mean(x["acc"] for x in q)
        rows.append([lab, f"{q[0]['lr']:g}", f"{100*mean(x['val'] for x in q):.1f}", f"{100*a:.1f}", gap(a),
                     f"{mean(x['sops'] for x in q)/1000:.0f}", f"{mean(x['rate'] for x in q):.2f}"])
    write(out, "tab_x_row.tex", "lrrrrrr",
          [r"Recurrent unit (256 units) & Rate & Val. & Test & Gap & Spike ops & Firing \\",
           r" & & (\%) & (\%) & (points) & (thousand) & share \\"], rows)


def row_time_table(out):
    S = R("cpu/res_row_summary.json")
    names = (("same", "Same shape"), ("strict", "At least as accurate"), ("margin", "Within one point"))
    rows = []
    for var, title in (("learned", "Learned decay and threshold"), ("fixed", "Decay 0.5, as in Appendix~\\ref{sec:rows}")):
        rows.append(r"\multicolumn{6}{@{}l}{\emph{" + title + r"}} \\")
        for key, lab in names:
            if var == "fixed" and key == "margin":
                continue
            v, s = S["vec"][var]["rows"][key], S["sc"][var]["rows"][key]
            kind = "leaky " if v["kind"] == "leaky" else ""
            rows.append([lab, f"{v['width']} {kind}units".replace("  ", " "), f"{100*v['acc']:.1f}", f"{v['r']:.2f}",
                         f"{v['time_ratio']:.2f}", f"{s['time_ratio']:.2f}"])
        if var == "learned":
            rows.append(r"\addlinespace")
    write(out, "tab_x_rowtime.tex", "llrrrr",
          [r"Conventional network & Size & Test (\%) & $r$ & \multicolumn{2}{c}{Time ratio} \\",
           r" & & & & vector & scalar \\"], rows)


def izh_table(out):
    main = {s: R(f"../res_vision_{s}.json")["runs"] for s in SEEDS}
    summ = R("../out/summary.json")["vision"]
    rows = []
    for arch in ("mlp", "cnn"):
        ann = [[r for r in main[s] if r["arch"] == arch and r["model"] == "ann"][0] for s in SEEDS]
        M = ann[0]["dense_macs"]
        lif, izh = [], []
        for s in SEEDS:
            per = [p for e in summ if e["arch"] == arch and e["method"] == "direct" for p in e["per"] if p["seed"] == s][0]
            lif.append([r for r in main[s] if r["arch"] == arch and r["model"] == "trained"
                        and r["coding"] == "direct" and r["T"] == per["T"]][0])
            c = [R(f"runs/img_{arch}_izh_T{T}_s{s}.json") for T in (1, 2, 4, 8, 16)]
            ok = [x for x in c if x["val"] >= ann[s]["val"] - 0.01 - 1e-9]
            izh.append(min(ok, key=lambda x: x["T"]))
        rows.append([arch.upper(), "conventional", "--", f"{100*mean(a['acc'] for a in ann):.1f}", "--", "--", "--"])
        for lab, q in (("LIF", lif), ("Izhikevich", izh)):
            rate = [x["rate"] for x in q]
            rows.append(["", lab, ", ".join(str(x["T"]) for x in q), f"{100*mean(x['acc'] for x in q):.1f}",
                         f"{mean(x['sops'] for x in q)/M:.2f}", f"{mean(x['analog_macs'] for x in q)/M:.2f}",
                         f"{mean(rate):.2f}"])
        print(arch, "izh r per seed", [round(x["sops"] / M, 3) for x in izh], "lif", [round(x["sops"] / M, 3) for x in lif],
              "izh acc", [x["acc"] for x in izh])
        if arch == "mlp":
            rows.append(r"\addlinespace")
    write(out, "tab_x_izh.tex", "llrrrrr",
          [r"Pair & Unit & $T$ (seeds) & Test (\%) & $r$ & $d$ & Firing share \\"], rows)


def stdp_table(out):
    rows = []
    for item in (("STDP, 100 units, 100 steps", "stdp_N100"), ("STDP, 100 units, 50 steps", "stdp_N100_T50"),
                     ("STDP, 400 units, 100 steps", "stdp_N400"), None,
                     ("Competitive, 64 units", "comp_N64"), ("Competitive, 100 units", "comp_N100"),
                     ("Competitive, 150 units", "comp_N150"), ("Competitive, 400 units", "comp_N400")):
        if item is None:
            rows.append(r"\addlinespace")
            continue
        lab, key = item
        q = runs(key)
        m = lambda k: mean(x[k] for x in q)
        if key.startswith("stdp"):
            ops, nz = m("sops"), "--"
            o = f"{ops/1000:.0f}"
        else:
            o, nz = f"{m('dense_macs')/1000:.0f}", f"{m('nonzero_macs')/1000:.1f}"
        rows.append([lab, f"{100*m('val'):.1f}", f"{100*m('acc'):.1f}", o, nz, f"{m('learn_ops_per_image')/1000:.0f}"])
    write(out, "tab_x_stdp.tex", "lrrrrr",
          [r"Learner & Val. & Test & Operations & Skipping & Learning \\",
           r" & (\%) & (\%) & (thousand) & zeros & (thousand) \\"], rows)
    for a, b in (("stdp_N100", "comp_N100"), ("stdp_N400", "comp_N400"), ("stdp_N100", "comp_N64"),
                 ("stdp_N400", "comp_N150"), ("stdp_N100_T50", "comp_N64")):
        p, q = runs(a), runs(b)
        m = lambda c, k: mean(x[k] for x in c)
        print(a, "vs", b, "gap", round(100 * (m(q, "acc") - m(p, "acc")), 2), "dense x", round(m(p, "sops") / m(q, "dense_macs"), 2),
              "nz x", round(m(p, "sops") / m(q, "nonzero_macs"), 2), "learn x",
              round(m(p, "learn_ops_per_image") / m(q, "learn_ops_per_image"), 2))


def lowbit_table(out):
    S = R("res_lowbit_summary.json")
    rows = []
    for arch in ("mlp", "cnn"):
        o = S[arch]
        g8 = [g for g in o["grid"] if g["side"] == "ann" and g["k"] == 8 and g["lam"] == 0][0]
        rows.append([arch.upper(), "conventional, 8-bit activations", "no", "8", f"{100*g8['acc']:.1f}", f"{g8['ops']/1000:.1f}"])
        for key, lab, pen in (("ann_nopen", "conventional, fewest operations", "no"),
                              ("ann_pen", "conventional, fewest operations", "yes"),
                              ("snn_nopen", "spiking, fewest operations", "no"),
                              ("snn_pen", "spiking, fewest operations", "yes")):
            q = o["pick"][key]
            assert all(p is not None for p in q)
            k = ", ".join(str(p["bits"] or p["T"]) for p in q)
            rows.append(["", lab, pen, k, f"{100*mean(p['acc'] for p in q):.1f}", f"{mean(p['ops'] for p in q)/1000:.1f}"])
        for pen in ("nopen", "pen"):
            a, s = (mean(p["ops"] for p in o["pick"][f"{x}_{pen}"]) for x in ("ann", "snn"))
            print(arch, pen, "spiking/conventional ops", round(s / a, 3))
        print(arch, "float", o["float_acc"])
        if arch == "mlp":
            rows.append(r"\addlinespace")
    write(out, "tab_x_lowbit.tex", "llcrrr",
          [r"Pair & Network & Penalty & $b$ or $T$ & Test & Operations \\",
           r" & & & (seeds) & (\%) & (thousand) \\"], rows)


def crossbar_table(out):
    S = R("res_crossbar.json")
    rows = []
    for arch in ("mlp", "cnn"):
        o = S[arch]
        for i, (key, lab) in enumerate((("conv8", "conventional, 8-bit"),
                                        ("convlow", f"conventional, {o['low_bits']}-bit"),
                                        ("spiking", f"spiking, $T={o['T']}$"))):
            x = o["rows"][key]
            rows.append([arch.upper() if i == 0 else "", lab, f"{100*x['acc']:.1f}", f"{x['A']/1000:.0f}", f"{x['C']/1000:.1f}"])
        if arch == "mlp":
            rows.append(r"\addlinespace")
    write(out, "tab_x_crossbar.tex", "llrrr",
          [r"Pair & Network & Test & Cell reads $A$ & Read-outs $C$ \\",
           r" & & (\%) & (thousand) & (thousand) \\"], rows)


def lr_table(out):
    S = R("cpu/res_img_lr_summary.json")
    rows = []
    for arch in ("mlp", "cnn"):
        for coding in ("rate", "direct"):
            v, s = S[f"vec {arch} {coding}"], S[f"sc {arch} {coding}"]
            f = lambda x: f"{x[1]:.2f} ({x[0]:.2f}--{x[2]:.2f})"
            rows.append([arch.upper(), f"trained, {coding}", f"{100*v['acc_same']:.1f}", f"{100*v['acc_spk']:.1f}",
                         f"{100*v['acc_equal']:.1f}", f(v["ratio_same"]), f(v["ratio_equal"]), f(s["ratio_same"]),
                         f(s["ratio_equal"])])
        if arch == "mlp":
            rows.append(r"\addlinespace")
    write(out, "tab_x_lr.tex", "llrrrllll",
          [r" & & \multicolumn{3}{c}{Test accuracy (\%)} & \multicolumn{2}{c}{Vector instructions} & \multicolumn{2}{c}{Scalar} \\",
           r"Pair & Spiking version & same shape & spiking & equal & same shape & equal accuracy & same shape & equal accuracy \\"], rows)


def sim_table(out):
    b1, b2, b3 = R("res_brian_lif.json"), R("res_brian_izh.json"), R("res_brian_stdp.json")
    L = R("res_libs.json")
    for b in (b1, b2):
        assert b["neurons_with_equal_count"] == b["neurons_compared"] and b["max_abs_output_difference"] == 0 \
            and abs(b["sops_brian"] - b["sops_torch"]) < 1e-9
    assert b3["image_unit_counts_equal"] == b3["image_unit_counts"] and b3["spikes_brian"] == b3["spikes_numpy"]
    rows = [["Brian 2", f"LIF MLP, $T={b1['T']}$, 100 images", "all 51,200 spike counts, outputs and operations equal"],
            ["Brian 2", f"Izhikevich MLP, $T={b2['T']}$, 100 images", "all 51,200 spike counts, outputs and operations equal"],
            ["Brian 2", "STDP rule, 20 units, 30 images", f"all {b3['image_unit_counts']} spike counts equal; weights equal to rounding"]]
    m, c = L["mlp"], L["cnn"]
    for x in (m, c):
        assert x["spikingjelly"]["same_prediction"] == 1000 and abs(x["spikingjelly"]["spikes"] - x["ours"]["spikes"]) < 1e-6
        n = x["neurobench_spikingjelly"]["SynapticOperations"]
        assert abs(n["Effective_ACs"] - x["ours"]["sops"]) < 0.01 and abs(n["Effective_MACs"] - x["ours"]["analog_macs"]) < 0.01
    rows += [["SpikingJelly", "LIF MLP and CNN, $T=4$, 1,000 images", "same predictions and spike counts"],
             ["NeuroBench", "operation counts of those networks", "additions and multiply-accumulates equal ours"],
             ["snnTorch", "the same networks", f"same prediction on {m['snntorch']['same_prediction']} and {c['snntorch']['same_prediction']} images; reset differs"],
             ["NengoLoihi", "converted MLP, 8 to 128 steps, 1,000 images", "Table~\\ref{tab:loihi}"]]
    write(out, "tab_x_sim.tex", r">{\raggedright\arraybackslash}p{0.19\columnwidth}>{\raggedright\arraybackslash}p{0.34\columnwidth}>{\raggedright\arraybackslash}p{0.37\columnwidth}",
          [r"Tool & Compared & Outcome \\"], rows)
    N = R("res_nengo.json")["rows"]
    rows = [[str(r["T"]), f"{100*r['ours_acc']:.1f}", f"{r['ours_spikes']:,.0f}", f"{100*r['emulator_acc']:.1f}",
             f"{r['emulator_spikes']:,.0f}", f"{r['float_loihi_rule_spikes']:,.0f}", f"{r['emulator_agrees_with_ours']/10:.1f}"]
            for r in N]
    write(out, "tab_x_loihi.tex", "rrrrrrr",
          [r" & \multicolumn{2}{c}{Our neuron} & \multicolumn{2}{c}{Emulator} & Float, & Same \\",
           r"$T$ & acc. & spikes & acc. & spikes & Loihi rule & answer (\%) \\"], rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
    o = ap.parse_args().out
    os.makedirs(o, exist_ok=True)
    for f in (row_table, row_time_table, izh_table, stdp_table, lowbit_table, crossbar_table, lr_table, sim_table):
        f(o)
