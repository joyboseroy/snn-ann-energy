"""Does each network of a matched pair keep its quality at 8 bits?

Weights of both networks: signed 8-bit with one scale per output unit. Biases, thresholds and
membrane potentials stay in high precision. Non-spiking networks also get 8-bit inputs to every
matrix multiplication (one scale per tensor, taken from the batch). Normalisation, softmax and
gate functions stay in floating point.

Image networks are retrained with the same random numbers as vision.py (checked against the
saved test accuracy). Text networks are loaded from the files written by lang.py (checked
against the saved test loss).

Usage: python quant8.py --part images --out res_quant_images.json
       python quant8.py --part text --data input.txt --out res_quant_text.json
"""
import argparse, json, math
import torch
import torch.nn as nn
import torch.nn.functional as F


def qweight(w):
    flat = w.reshape(w.shape[0], -1)
    s = flat.abs().amax(1).clamp(min=1e-12) / 127
    s = s.view(-1, *([1] * (w.dim() - 1)))
    return torch.round(w / s).clamp(-127, 127) * s


def qact(x):
    top = 255 if x.min() >= 0 else 127
    s = x.abs().max().clamp(min=1e-12) / top
    return torch.round(x / s) * s


@torch.no_grad()
def quantise_weights(model):
    for m in model.modules():
        if isinstance(m, (nn.Linear, nn.Conv2d, nn.Embedding, nn.LSTMCell)):
            for name, p in m.named_parameters(recurse=False):
                if "weight" in name:
                    p.copy_(qweight(p))


# ------------------------------------------------------------------ images
def images(out):
    import vision
    summary = json.load(open("out/summary.json"))["vision"]
    tr, va, te = vision.load()
    res = []
    for seed in (0, 1, 2):
        ref = json.load(open(f"res_vision_{seed}.json"))["runs"]
        for kind in ("mlp", "cnn"):
            torch.manual_seed(seed)
            ann = vision.ANN(kind)
            vision.train(ann, tr, va, 20, seed, 1e-3)
            acc = vision.accuracy(ann, te)
            want = [r for r in ref if r["arch"] == kind and r["model"] == "ann"][0]["acc"]
            assert abs(acc - want) < 1e-6, (seed, kind, acc, want)
            Ws = vision.normalise(ann, tr)
            chosen = {e["method"]: [p for p in e["per"] if p["seed"] == seed][0]
                      for e in summary if e["arch"] == kind}
            # converted network
            c = chosen["converted"]
            a8 = vision.run_converted(kind, [qweight(w) for w in Ws], te, [c["T"]])[0]["acc"]
            res.append(dict(seed=seed, arch=kind, method="converted", T=c["T"], acc=c["acc"], acc8=a8))
            print(res[-1], flush=True)
            # trained spiking networks
            for coding in ("rate", "direct"):
                c = chosen[coding]
                torch.manual_seed(seed)
                m = vision.SNN(kind, c["T"], coding)
                vision.train(m, tr, va, 20, seed, 1e-3)
                acc = vision.accuracy(m, te)
                assert abs(acc - c["acc"]) < 1e-6, (seed, kind, coding, acc, c["acc"])
                quantise_weights(m)
                res.append(dict(seed=seed, arch=kind, method=coding, T=c["T"], acc=acc,
                                acc8=vision.accuracy(m, te)))
                print(res[-1], flush=True)
            # non-spiking network: 8-bit weights and layer inputs
            quantise_weights(ann)
            hooks = [l.register_forward_pre_hook(lambda mod, x: (qact(x[0]),)) for l in ann.L]
            res.append(dict(seed=seed, arch=kind, method="ann", acc=want, acc8=vision.accuracy(ann, te)))
            for h in hooks:
                h.remove()
            print(res[-1], flush=True)
            json.dump(res, open(out, "w"), indent=1)


# ------------------------------------------------------------------ text
def recurrent_ann(model, kind, q):
    """The non-spiking LSTM or RNN written as an explicit loop; q is applied to matrix inputs."""
    def forward(x, rec=None):
        e = q(torch.tanh(model.emb(x)))
        B, L, _ = e.shape
        h = e.new_zeros(B, 256)
        outs = []
        if kind == "lstm":
            cell = model.cell
            gi = e @ cell.weight_ih.t() + cell.bias_ih + cell.bias_hh
            c = e.new_zeros(B, 256)
            for t in range(L):
                i, f, g, o = (gi[:, t] + q(h) @ cell.weight_hh.t()).chunk(4, 1)
                c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
                h = torch.sigmoid(o) * torch.tanh(c)
                outs.append(h)
        else:
            a = model.inp(e)
            for t in range(L):
                h = torch.tanh(a[:, t] + model.rec(q(h)))
                outs.append(h)
        return model.out(q(torch.stack(outs, 1)))
    return forward


class Wrapped:
    def __init__(self, f):
        self.f = f

    def __call__(self, x, rec=None):
        return self.f(x, rec)

    def eval(self):
        pass

    def train(self):
        pass


def text(data, out):
    import lang
    _, _, te, vocab = lang.load(data)
    res = []
    for seed in (0, 1):
        saved = {r["model"]: r for r in json.load(open(f"res_lang_{seed}.json"))["runs"]}
        saved.update({r["model"]: r for r in json.load(open(f"res_stf_{seed}.json"))["runs"]})
        for name in ("lstm", "slstm", "rnn", "rsnn", "tf", "stf1", "stf2", "stf4"):
            model, seq = lang.make(name, vocab)[:2]
            state = torch.load(f"{name}_seed{seed}.pt", weights_only=True)
            model.load_state_dict(state)
            model.eval()
            want = saved[name]["bpc"]
            acc = lang.evaluate(model, te, seq)[0]
            assert abs(acc - want) < 2e-3, (seed, name, acc, want)
            if name in ("lstm", "rnn"):
                check = lang.evaluate(Wrapped(recurrent_ann(model, name, lambda z: z)), te, seq)[0]
                assert abs(check - want) < 2e-3, (seed, name, check, want)
                quantise_weights(model)
                q8 = lang.evaluate(Wrapped(recurrent_ann(model, name, qact)), te, seq)[0]
            else:
                quantise_weights(model)
                if name == "tf":
                    for m in model.modules():
                        if isinstance(m, nn.Linear):
                            m.register_forward_pre_hook(lambda mod, x: (qact(x[0]),))
                    for b in model.blocks:                  # queries, keys and values
                        for m in (b.q, b.k, b.v):
                            m.register_forward_hook(lambda mod, x, y: qact(y))
                q8 = lang.evaluate(model, te, seq)[0]
            res.append(dict(seed=seed, model=name, bpc=want, bpc8=q8))
            print(res[-1], flush=True)
            json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["images", "text"], required=True)
    ap.add_argument("--data")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(1)
    with torch.no_grad() if a.part == "text" else torch.enable_grad():
        images(a.out) if a.part == "images" else text(a.data, a.out)
