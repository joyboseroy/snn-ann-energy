"""Four versions of one gated recurrent network on character-level text.

  ann    conventional GRU, 8-bit weights and 8-bit messages
  delta  the same network passing on only changes larger than a threshold
  snn    the same layers and widths, every message a binary spike, T timesteps per character

All versions get the same number of training steps: a first phase and a shorter second phase in
which weights (and messages) are rounded to 8 bits.

Usage: python gru4.py --kind ann --H 256 --seed 0 --data input.txt --outdir runs
"""
import argparse, json, math, os, time
import torch
import torch.nn as nn
import torch.nn.functional as F

E, SEQ, BATCH = 64, 100, 64


def load(path):
    text = open(path, encoding="utf-8").read()
    chars = sorted(set(text))
    ix = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([ix[c] for c in text], dtype=torch.long)
    n = len(data)
    return data[: int(0.9 * n)], data[int(0.9 * n): int(0.95 * n)], data[int(0.95 * n):], len(chars)


@torch.jit.script
def q8(v):
    return v + (torch.clamp(torch.round(v * 127), -127.0, 127.0) / 127 - v).detach()


@torch.jit.script
def qrow(w):
    s = w.detach().abs().amax(1, keepdim=True).clamp(min=1e-12) / 127
    return w + (torch.round(w / s) * s - w).detach()


@torch.jit.script
def spike(v, k: float):
    sg = v / (1 + k * v.abs())
    return (v >= 0).to(v.dtype) + sg - sg.detach()


@torch.jit.script
def loop_ann(gi, wh, bh, wo, bo, theta: float, quant: bool):
    """Dense (theta < 0) or delta recurrent loop. gi: input currents (B, L, 3H) with biases."""
    B, L = gi.shape[0], gi.shape[1]
    H = wh.shape[1]
    h = torch.zeros(B, H)
    msg = torch.zeros(B, H)                     # value last passed on
    ev = torch.zeros(())
    change = torch.zeros(())
    msgs = []
    steps = gi.unbind(1)                        # indexing inside the loop makes training slow
    for t in range(L):
        ir, iz, inn = steps[t].chunk(3, 1)
        hr, hz, hn = (msg @ wh.t() + bh).chunk(3, 1)
        r = torch.sigmoid(ir + hr)
        z = torch.sigmoid(iz + hz)
        n = torch.tanh(inn + r * hn)
        h = (1 - z) * n + z * h
        m = q8(h) if quant else h
        if theta < 0:
            msg = m
        else:
            mask = (m - msg).abs() > theta
            change = change + (m - msg).abs().mean()
            ev = ev + mask.sum()
            msg = torch.where(mask, m, msg)
        msgs.append(msg)
    hs = torch.stack(msgs, 1)
    return hs @ wo.t() + bo, ev, change / L


@torch.jit.script
def loop_snn(gi, wh, bh, wo, bo, th, gain, T: int, k: float):
    B, L = gi.shape[0], gi.shape[1]
    H = wh.shape[1]
    h = torch.zeros(B, H)
    s = torch.zeros(B, H)
    fired = torch.zeros(())
    carried = torch.zeros(())                   # spikes that reach the recurrent weights
    outs = []
    steps = gi.unbind(1)
    for t in range(L):
        ir, iz, inn = steps[t].chunk(3, 1)
        total = torch.zeros(B, H)
        for u in range(T):
            carried = carried + s.detach().sum()
            hr, hz, hn = (s @ wh.t() + bh).chunk(3, 1)
            r = torch.sigmoid(ir + hr)
            z = torch.sigmoid(iz + hz)
            n = torch.tanh(inn + r * hn)
            h = (1 - z) * n + z * h
            s = spike(h - th, k)
            total = total + s
            fired = fired + s.detach().sum()
        outs.append(total / T)
    hs = torch.stack(outs, 1)
    return (hs @ wo.t()) * gain + bo, fired, carried


class Net(nn.Module):
    def __init__(self, vocab, H, kind, T=1, k=5.0):
        super().__init__()
        self.vocab, self.H, self.kind, self.T, self.k = vocab, H, kind, T, k
        self.emb = nn.Embedding(vocab, E)
        self.gru = nn.GRU(E, H, batch_first=True)           # holds the weights; same init for all
        self.out = nn.Linear(H, vocab)
        if kind == "snn":
            self.th_e = nn.Parameter(torch.zeros(E))
            self.th_h = nn.Parameter(torch.full((H,), 0.1))
            self.gain = nn.Parameter(torch.tensor(3.0))

    def forward(self, x, quant=False, theta=None, stats=False):
        g = self.gru
        wi, wh, wo = g.weight_ih_l0, g.weight_hh_l0, self.out.weight
        if quant:
            wi, wh, wo = qrow(wi), qrow(wh), qrow(wo)
        e = self.emb(x)
        if self.kind == "snn":
            e = spike(e - self.th_e, self.k)
            gi = e @ wi.t() + g.bias_ih_l0
            y, fired, carried = loop_snn(gi, wh, g.bias_hh_l0, wo, self.out.bias, self.th_h,
                                         self.gain / 3.0, self.T, self.k)
            if not stats:
                return y, None
            B, L = x.shape
            n_in = e.detach().sum().item()
            sops = n_in * 3 * self.H + carried.item() * 3 * self.H + fired.item() * self.vocab
            return y, {"sops": sops / (B * L), "spikes": (n_in + fired.item()) / (B * L),
                       "rate_h": fired.item() / (B * L * self.T * self.H), "rate_e": n_in / (B * L * E),
                       "updates": E + 4 * self.H * self.T}
        e = torch.tanh(e)
        if quant:
            e = q8(e)
        th = -1.0 if theta is None else float(theta)
        if theta is None and not quant and not stats:       # fast path for the first phase
            h, _ = g(e)
            return self.out(h), None
        ev_x = torch.zeros(())
        if theta is not None:                               # delta coding of the input vector too
            held = torch.zeros(e.shape[0], E)
            cols, ch = [], torch.zeros(())
            for et in e.unbind(1):
                m = (et - held).abs() > th
                ev_x = ev_x + m.sum()
                held = torch.where(m, et, held)
                cols.append(held)
            e = torch.stack(cols, 1)
        gi = e @ wi.t() + g.bias_ih_l0
        y, ev, change = loop_ann(gi, wh, g.bias_hh_l0, wo, self.out.bias, th, quant)
        st = {"change": change}
        if stats:
            B, L = x.shape
            if theta is None:
                st["macs"] = (E * 3 * self.H + 3 * self.H * self.H + self.H * self.vocab)
            else:
                st["changes_x"] = ev_x.item() / (B * L)
                st["changes_h"] = ev.item() / (B * L)
                st["sops"] = st["changes_x"] * 3 * self.H + st["changes_h"] * (3 * self.H + self.vocab)
                st["share"] = (ev_x.item() + ev.item()) / (B * L * (E + self.H))
        return y, st


@torch.no_grad()
def evaluate(model, data, quant=True, theta=None, windows=None):
    L = 500
    n = (len(data) - 1) // L
    x = data[: n * L].view(n, L)
    y = data[1: n * L + 1].view(n, L)
    if windows:
        x, y = x[:windows], y[:windows]
    tot, m, agg = 0.0, 0, {}
    for xb, yb in zip(x.split(32), y.split(32)):
        logits, st = model(xb, quant=quant, theta=theta, stats=True)
        tot += F.cross_entropy(logits.flatten(0, 1), yb.flatten(), reduction="sum").item()
        m += yb.numel()
        for k, v in st.items():
            if k != "change":
                agg[k] = agg.get(k, 0.0) + v * len(xb)
    return {"bpc": tot / m / math.log(2), **{k: v / len(x) for k, v in agg.items()}}


def run_phase(model, tr, steps, lr, gen, quant, theta=None, lam=0.0, tag=""):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr / 10)
    t0 = time.time()
    for step in range(steps):
        start = torch.randint(0, len(tr) - SEQ - 1, (BATCH,), generator=gen)
        chunk = tr[start[:, None] + torch.arange(SEQ + 1)]
        logits, st = model(chunk[:, :-1], quant=quant, theta=theta)
        loss = F.cross_entropy(logits.flatten(0, 1), chunk[:, 1:].flatten())
        if theta is not None:
            loss = loss + lam * st["change"]
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sch.step()
        if (step + 1) % 200 == 0:
            print(tag, step + 1, f"{loss.item() / math.log(2):.3f} {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["ann", "delta", "snn"], required=True)
    ap.add_argument("--H", type=int, required=True)
    ap.add_argument("--T", type=int, default=1)
    ap.add_argument("--theta", type=float)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--ft", type=int, default=400)
    ap.add_argument("--lr", type=float, default=4e-3)
    ap.add_argument("--k", type=float, default=5.0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    tr, va, te, vocab = load(a.data)
    name = f"{a.kind}_H{a.H}" + (f"_T{a.T}" if a.kind == "snn" else "") + \
           (f"_th{a.theta}" if a.kind == "delta" else "") + f"_s{a.seed}{a.tag}"
    t0 = time.time()
    torch.manual_seed(a.seed)
    model = Net(vocab, a.H, "snn" if a.kind == "snn" else "ann", a.T, a.k)
    if a.kind == "delta":
        # starts from the conventional network of the same width and seed after its first phase
        base = torch.load(os.path.join(a.outdir, f"base_H{a.H}_s{a.seed}.pt"), weights_only=True)
        model.load_state_dict(base)
    else:
        run_phase(model, tr, a.steps, a.lr, torch.Generator().manual_seed(1000 + a.seed),
                  quant=False, tag=name)
        if a.kind == "ann":
            torch.save(model.state_dict(), os.path.join(a.outdir, f"base_H{a.H}_s{a.seed}.pt"))
    theta = a.theta if a.kind == "delta" else None
    if a.ft:
        run_phase(model, tr, a.ft, a.lr / 4, torch.Generator().manual_seed(2000 + a.seed),
                  quant=True, theta=theta, lam=0.5, tag=name + " 8-bit")
    res = {"name": name, "kind": a.kind, "H": a.H, "T": a.T if a.kind == "snn" else 1, "theta": theta,
           "seed": a.seed, "steps": a.steps, "ft": a.ft, "lr": a.lr, "k": a.k,
           "params": sum(p.numel() for p in model.parameters()),
           "val": evaluate(model, va, True, theta), "test": evaluate(model, te, True, theta),
           "seconds": time.time() - t0}
    torch.save(model.state_dict(), os.path.join(a.outdir, name + ".pt"))
    json.dump(res, open(os.path.join(a.outdir, name + ".json"), "w"), indent=1)
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
