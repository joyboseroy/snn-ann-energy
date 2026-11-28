"""How often do a spiking network and a conventional one give the same answer on the same test input?

For every pair we compare predicted classes (images) or predicted next characters (text) on the test
set, in floating point except for the GRU study (8-bit weights, as there).
  cross  : spiking network of seed i against conventional network of seed j, i != j
  control: conventional network of seed i against conventional network of seed j, i < j
  same   : spiking network against its counterpart of the same seed (same starting weights)

Image networks that were not saved are retrained exactly as in vision.py; the script stops if a
test accuracy differs from the recorded one.

Usage (from the code folder): python agree/agree.py --data input.txt --out agree/res_agree.json
"""
import argparse, itertools, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "cpu"), os.path.join(ROOT, "gru4")]
import torch
import vision, rowrnn, lang, gru4

torch.set_num_threads(1)
SEEDS = (0, 1, 2)


def record(folder, name):
    """A saved result file: the one written by a fresh run, else the copy under results/."""
    p = os.path.join(ROOT, folder, name)
    if not os.path.exists(p):
        p = os.path.join(ROOT, folder, "results", name)
    return json.load(open(p))


def share(a, b):
    return (a == b).float().mean().item()


def mean(x):
    return sum(x) / len(x)


def summarise(name, conv, spk, truth, quality):
    """conv, spk: dicts seed -> predictions."""
    s = sorted(conv)
    r = {"pair": name, "seeds": len(s), "inputs": int(truth.numel()),
         "quality_conv": mean([quality["conv"][i] for i in s]),
         "quality_spk": mean([quality["spk"][i] for i in s]),
         "cross": mean([share(spk[i], conv[j]) for i in s for j in s if i != j]),
         "control": mean([share(conv[i], conv[j]) for i, j in itertools.combinations(s, 2)]),
         "same": mean([share(spk[i], conv[i]) for i in s])}
    print(json.dumps(r), flush=True)
    return r


def images():
    tr, va, te = vision.load()
    chosen = json.load(open(os.path.join(ROOT, "out/summary.json")))["vision"]
    out = []
    for kind in ("mlp", "cnn"):
        conv, qc = {}, {}
        spk = {m: {} for m in ("converted", "rate", "direct")}
        qs = {m: {} for m in spk}
        for seed in SEEDS:
            ref = record("", f"res_vision_{seed}.json")["runs"]
            torch.manual_seed(seed)
            ann = vision.ANN(kind)
            vision.train(ann, tr, va, 20, seed, 1e-3)
            with torch.no_grad():
                conv[seed] = ann(te[0]).argmax(1)
            qc[seed] = share(conv[seed], te[1])
            want = [r for r in ref if r["arch"] == kind and r["model"] == "ann"][0]["acc"]
            assert abs(qc[seed] - want) < 1e-6
            T = {e["method"]: [p for p in e["per"] if p["seed"] == seed][0]["T"]
                 for e in chosen if e["arch"] == kind}
            # converted network: the loop of vision.run_converted, keeping the predicted class
            spk["converted"][seed] = converted_predictions(kind, vision.normalise(ann, tr), te, T["converted"])
            qs["converted"][seed] = share(spk["converted"][seed], te[1])
            want = [r for r in ref if r["arch"] == kind and r["model"] == "converted"
                    and r["T"] == T["converted"]][0]["acc"]
            assert abs(qs["converted"][seed] - want) < 1e-6, (qs["converted"][seed], want)
            for coding in ("rate", "direct"):
                torch.manual_seed(seed)
                m = vision.SNN(kind, T[coding], coding)
                vision.train(m, tr, va, 20, seed, 1e-3)
                with torch.no_grad():
                    spk[coding][seed] = m(te[0], gen=torch.Generator().manual_seed(99)).argmax(1)
                qs[coding][seed] = share(spk[coding][seed], te[1])
                want = [r for r in ref if r["arch"] == kind and r.get("coding") == coding
                        and r["T"] == T[coding]][0]["acc"]
                assert abs(qs[coding][seed] - want) < 1e-6
        for m in spk:
            out.append(summarise(f"{kind} {m}", conv, spk[m], te[1], {"conv": qc, "spk": qs[m]}))
    return out


@torch.no_grad()
def converted_predictions(kind, Ws, d, T):
    """The simulation loop of vision.run_converted for one number of timesteps, returning the
    predicted class of every image (the original returns accuracy and operation counts only)."""
    L = vision.layers(kind)
    for l, w in zip(L, Ws):
        l.weight.copy_(w)
    n, pred = len(L), []
    for b in torch.arange(len(d[0])).split(250):
        x = d[0][b]
        if kind == "cnn":
            x = x.view(-1, 1, 28, 28)
        cur = vision.apply(L[0], x)
        v = [torch.zeros_like(cur)] + [None] * (n - 1)
        for t in range(T):
            v[0] = v[0] + cur
            s = [None if v[i] is None else (v[i] >= 1.0).float() for i in range(n - 1)]
            for i in range(1, n):
                if s[i - 1] is None:
                    continue
                z = vision.apply(L[i], s[i - 1])
                v[i] = z if v[i] is None else v[i] + z
            for i in range(n - 1):
                if s[i] is not None:
                    v[i] = v[i] - s[i]
        out = v[n - 1] if v[n - 1] is not None else torch.zeros(len(b), 10)
        pred.append(out.argmax(1))
    return torch.cat(pred)


def rows():
    tr, va, te = vision.load()
    out = []
    for kind in ("rnn", "lstm"):
        P, Q = {"conv": {}, "spk": {}}, {"conv": {}, "spk": {}}
        for seed in SEEDS:
            for key, spiking, name in (("conv", False, "ann"), ("spk", True, "snn")):
                m = rowrnn.RowNet(kind, spiking)
                m.load_state_dict(torch.load(os.path.join(ROOT, f"cpu/row_{kind}_{name}_seed{seed}.pt"),
                                             weights_only=True))
                with torch.no_grad():
                    P[key][seed] = m(te[0]).argmax(1)
                Q[key][seed] = share(P[key][seed], te[1])
                rec = record("cpu", f"res_row_{kind}_{seed}.json")
                want = [r for r in rec if r["spiking"] == spiking][0]["acc"]
                assert abs(Q[key][seed] - want) < 1e-6, (kind, seed, spiking, Q[key][seed], want)
        out.append(summarise(f"row {kind}", P["conv"], P["spk"], te[1], Q))
    return out


@torch.no_grad()
def next_chars(model, data, seq):
    """Predicted and true next characters on consecutive test windows, as in lang.evaluate."""
    model.eval()
    n = (len(data) - 1) // seq
    idx = torch.arange(n)[:, None] * seq + torch.arange(seq + 1)
    pred = [model(data[b][:, :-1]).argmax(-1).flatten() for b in idx.split(32)]
    return torch.cat(pred), data[idx][:, 1:].flatten()


def text(path):
    _, _, te, vocab = lang.load(path)
    out = []
    for label, c, s_ in (("text rnn", "rnn", "rsnn"), ("text lstm", "lstm", "slstm"), ("text tf1", "tf", "stf1"),
                         ("text tf2", "tf", "stf2"), ("text tf4", "tf", "stf4")):
        P, Q = {"conv": {}, "spk": {}}, {"conv": {}, "spk": {}}
        for seed in (0, 1):
            for key, name in (("conv", c), ("spk", s_)):
                m, seq = lang.make(name, vocab)[:2]
                m.load_state_dict(torch.load(os.path.join(ROOT, f"{name}_seed{seed}.pt"), weights_only=True))
                P[key][seed], truth = next_chars(m, te, seq)
                Q[key][seed] = share(P[key][seed], truth)
                # the saved weights must reproduce the recorded test loss
                rec = "res_stf" if name.startswith("stf") else "res_lang"
                rec = record("", f"{rec}_{seed}.json")["runs"]
                want = [r for r in rec if r["model"] == name][0]["bpc"]
                got = lang.evaluate(m, te, seq)[0]
                assert abs(got - want) < 2e-3, (name, seed, got, want)
        out.append(summarise(label, P["conv"], P["spk"], truth, Q))
    return out


@torch.no_grad()
def gru(path):
    tr, va, te, vocab = gru4.load(path)
    runs = os.path.join(ROOT, "gru4/runs")
    L = 500
    n = (len(te) - 1) // L
    x, truth = te[: n * L].view(n, L), te[1: n * L + 1].view(n, L).flatten()

    def preds(kind, H, T, seed):
        name = f"{kind}_H{H}" + (f"_T{T}" if kind == "snn" else "") + f"_s{seed}"
        r = json.load(open(os.path.join(runs, name + ".json")))
        m = gru4.Net(vocab, H, kind, T, r["k"])
        m.load_state_dict(torch.load(os.path.join(runs, name + ".pt"), weights_only=True))
        logits = [m(xb, quant=True)[0] for xb in x.split(32)]
        p = torch.cat([z.argmax(-1).flatten() for z in logits])
        ce = sum(torch.nn.functional.cross_entropy(z.flatten(0, 1), y.flatten(), reduction="sum").item()
                 for z, y in zip(logits, truth.view(n, L).split(32))) / truth.numel() / 0.6931471805599453
        assert abs(ce - r["test"]["bpc"]) < 1e-3, (name, ce, r["test"]["bpc"])
        return p, ce

    out = []
    for label, conv_H in (("gru256 against 256", 256), ("gru256 against 96", 96)):
        P, Q = {"conv": {}, "spk": {}}, {"conv": {}, "spk": {}}
        for seed in SEEDS:
            for key, args in (("conv", ("ann", conv_H, 1)), ("spk", ("snn", 256, 1))):
                P[key][seed], _ = preds(*args, seed)
                Q[key][seed] = share(P[key][seed], truth)
        out.append(summarise(label, P["conv"], P["spk"], truth, Q))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--parts", default="images,rows,text,gru")
    a = ap.parse_args()
    results = []
    for part in a.parts.split(","):
        results += {"images": images, "rows": rows, "text": lambda: text(a.data), "gru": lambda: gru(a.data)}[part]()
        json.dump(results, open(a.out, "w"), indent=1)
