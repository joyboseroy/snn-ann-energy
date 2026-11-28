"""Write the table of answer agreement from res_agree.json.  Usage: python table.py res_agree.json OUT.tex"""
import json, sys
R = {r["pair"]: r for r in json.load(open(sys.argv[1]))}
rows = [("MLP converted", "mlp converted"), ("MLP rate", "mlp rate"), ("MLP direct", "mlp direct"),
        ("CNN converted", "cnn converted"), ("CNN rate", "cnn rate"), ("CNN direct", "cnn direct"), None,
        ("RNN, rows", "row rnn"), ("LSTM, rows", "row lstm"), None,
        ("RNN, text", "text rnn"), ("LSTM, text", "text lstm"), ("Transf., $T{=}1$", "text tf1"),
        ("Transf., $T{=}2$", "text tf2"), ("Transf., $T{=}4$", "text tf4"),
        ("GRU 256 / 256", "gru256 against 256"), ("GRU 256 / 96", "gru256 against 96")]
out = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
       r" & \multicolumn{2}{c}{Accuracy} & \multicolumn{2}{c}{Same answer} \\",
       r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
       r"Pair & Conv. & Spk. & Spk.--conv. & Conv.--conv. \\", r"\midrule"]
for row in rows:
    if row is None:
        out.append(r"\addlinespace")
        continue
    r = R[row[1]]
    out.append(row[0] + " & " + " & ".join(f"{100 * r[k]:.1f}" for k in
               ("quality_conv", "quality_spk", "cross", "control")) + r" \\")
out += [r"\bottomrule", r"\end{tabular}"]
open(sys.argv[2], "w").write("\n".join(out) + "\n")
