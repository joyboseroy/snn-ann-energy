"""The character RNN pair of lang.py with the same two-value learning-rate search on both sides,
and an adaptive-threshold (ALIF) version of the spiking unit.
Usage: python text_units.py --model alif --lr 0.01 --seed 0 --out runs/x.json   (model: rnn rsnn alif)"""
import argparse, json, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import torch
import torch.nn as nn
import torch.nn.functional as F
import lang

torch.set_num_threads(1)
torch.set_flush_denormal(True)


class ALIFRNN(lang.RNN):
    """lang.RNN (spiking) with a threshold that rises after each spike and decays back."""

    def __init__(self, vocab, b0=0.5, rho0=0.9):
        super().__init__(vocab, True)
        H = self.rec.out_features
        self.rho = nn.Parameter(torch.full((H,), math.log(rho0 / (1 - rho0))))
        self.bump = nn.Parameter(torch.full((H,), b0))

    def forward(self, x, rec=None):
        e = lang.spike(self.emb(x) - self.th_e)
        B, L, E = e.shape
        a = self.inp(e)
        H = self.rec.out_features
        h = a.new_zeros(B, H)
        v = a.new_zeros(B, H)
        w = a.new_zeros(B, H)
        beta, rho = torch.sigmoid(self.beta), torch.sigmoid(self.rho)
        outs = []
        for t in range(L):
            v = beta * v + a[:, t] + self.rec(h)
            h = lang.spike(v - 1.0 - self.bump * w)
            v = v - h.detach()
            w = rho * w + h
            outs.append(h)
        hs = torch.stack(outs, 1)
        if rec is not None:
            lang.add_spikes(rec, e, H)
            lang.add_spikes(rec, hs, self.vocab)
            rec["sops"] += hs[:, :-1].sum().item() * H
            rec["updates"] += B * L * (E + H)
            rec["tokens"] += B * L
        return self.out(hs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["rnn", "rsnn", "alif"])
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--data", default=os.path.join(HERE, "../gru4/input.txt"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tr, va, te, vocab = lang.load(a.data)
    torch.manual_seed(a.seed)
    if a.model == "alif":
        model, seq, batch, steps = ALIFRNN(vocab), 100, 64, 1500
    else:
        model, seq, batch, steps, _ = lang.make(a.model, vocab)
    g = torch.Generator().manual_seed(a.seed)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=a.lr / 20)
    t0 = time.time()
    for step in range(steps):
        start = torch.randint(0, len(tr) - seq - 1, (batch,), generator=g)
        chunk = tr[start[:, None] + torch.arange(seq + 1)]
        logits = model(chunk[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, vocab), chunk[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sch.step()
    val = lang.evaluate(model, va, seq, limit=200)[0]
    bpc = lang.evaluate(model, te, seq)[0]
    _, rec = lang.evaluate(model, te, seq, limit=60, count=True)
    n = rec.pop("tokens")
    slots, spikes = rec.pop("slots"), rec.pop("spikes")
    r = {"model": a.model, "lr": a.lr, "seed": a.seed, "val_bpc": val, "bpc": bpc, "steps": steps,
         "params": sum(p.numel() for p in model.parameters()),
         **{k: v / n for k, v in rec.items()}, "spikes": spikes / n,
         "rate": spikes / slots if slots else None, "seconds": time.time() - t0}
    json.dump(r, open(a.out, "w"), indent=1)
    torch.save(model.state_dict(), a.out.replace(".json", ".pt"))
    print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
