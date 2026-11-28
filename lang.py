"""Matched non-spiking and spiking character language models on Tiny Shakespeare.

Pairs (same layers, widths and connections):
  lstm  / slstm   LSTM with 256 units; in the spiking one the embedding and hidden outputs are spikes
  rnn   / rsnn    tanh recurrent layer against leaky integrate-and-fire recurrent layer, 256 units
  tf    / stf     2-layer, 128-wide, 4-head causal Transformer against a spiking one with T timesteps

Usage: python lang.py --seed 0 --data input.txt --out res_lang_0.json [--only lstm,slstm]
"""
import argparse, json, math, time
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)
E, H = 64, 256
D, HEADS, LAYERS, CTX = 128, 4, 2, 64
# settings of the spiking Transformer, chosen on validation text (see tune_stf.py)
DECAY = 0.5          # spiking attention: weight of an earlier position per step back
WIDE_GRADIENT = False  # set for the spiking Transformer: 1 / (1 + (pi * v)^2) instead of 1 / (1 + 5|v|)^2


def load(path):
    text = open(path, encoding="utf-8").read()
    chars = sorted(set(text))
    ix = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([ix[c] for c in text], dtype=torch.long)
    n = len(data)
    return data[: int(0.9 * n)], data[int(0.9 * n): int(0.95 * n)], data[int(0.95 * n):], len(chars)


class Spike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v):
        ctx.save_for_backward(v)
        return (v >= 0).to(v.dtype)

    @staticmethod
    def backward(ctx, g):
        v, = ctx.saved_tensors
        if WIDE_GRADIENT:
            return g / (1 + (math.pi * v) ** 2)
        return g / (1 + 5 * v.abs()) ** 2


spike = Spike.apply


def zero_counts():
    return dict(dense_macs=0.0, sops=0.0, attn_sops=0.0, updates=0.0, spikes=0.0, slots=0.0, tokens=0.0)


def add_spikes(rec, s, fan):
    n = s.sum().item()
    rec["spikes"] += n
    rec["slots"] += s.numel()
    rec["sops"] += n * fan


# ---------------------------------------------------------------- recurrent pairs
class LSTM(nn.Module):
    def __init__(self, vocab, spiking):
        super().__init__()
        self.spiking, self.vocab = spiking, vocab
        self.emb = nn.Embedding(vocab, E)
        self.cell = nn.LSTMCell(E, H)
        self.out = nn.Linear(H, vocab)
        if spiking:
            self.th_e = nn.Parameter(torch.zeros(E))
            self.th_h = nn.Parameter(torch.full((H,), 0.1))
            self.gain = nn.Parameter(torch.tensor(3.0))

    def forward(self, x, rec=None):
        e = self.emb(x)
        e = spike(e - self.th_e) if self.spiking else torch.tanh(e)
        B, L, _ = e.shape
        if not self.spiking:
            if not hasattr(self, "_fast"):
                object.__setattr__(self, "_fast", nn.LSTM(E, H, batch_first=True))
            w = {"weight_ih_l0": self.cell.weight_ih, "weight_hh_l0": self.cell.weight_hh,
                 "bias_ih_l0": self.cell.bias_ih, "bias_hh_l0": self.cell.bias_hh}
            h = torch.func.functional_call(self._fast, w, (e,))[0]
            if rec is not None:
                rec["dense_macs"] += B * L * ((E + H) * 4 * H + 7 * H + H * self.vocab)
                rec["tokens"] += B * L
            return self.out(h)
        wi, wh, b = self.cell.weight_ih, self.cell.weight_hh, self.cell.bias_ih + self.cell.bias_hh
        gi = e @ wi.t() + b
        h = e.new_zeros(B, H)
        c = e.new_zeros(B, H)
        outs = []
        for t in range(L):
            i, f, g, o = (gi[:, t] + h @ wh.t()).chunk(4, 1)
            c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
            h = spike(torch.sigmoid(o) * torch.tanh(c) - self.th_h)
            outs.append(h)
        hs = torch.stack(outs, 1)
        if rec is not None:
            add_spikes(rec, e, 4 * H)
            add_spikes(rec, hs, self.vocab)
            rec["sops"] += hs[:, :-1].sum().item() * 4 * H      # recurrent connections
            rec["updates"] += B * L * (E + 5 * H)               # embedding neurons, 4 gates and 1 output
            rec["tokens"] += B * L
        return self.out(hs) * self.gain / 3.0


class RNN(nn.Module):
    def __init__(self, vocab, spiking):
        super().__init__()
        self.spiking, self.vocab = spiking, vocab
        self.emb = nn.Embedding(vocab, E)
        self.inp = nn.Linear(E, H)
        self.rec = nn.Linear(H, H, bias=False)
        self.out = nn.Linear(H, vocab)
        with torch.no_grad():
            nn.init.orthogonal_(self.rec.weight, gain=0.5 if spiking else 0.9)
        if spiking:
            self.th_e = nn.Parameter(torch.zeros(E))
            self.beta = nn.Parameter(torch.full((H,), 1.0))
            with torch.no_grad():
                self.inp.weight *= 2.0

    def forward(self, x, rec=None):
        e = self.emb(x)
        e = spike(e - self.th_e) if self.spiking else torch.tanh(e)
        B, L, _ = e.shape
        a = self.inp(e)
        h = a.new_zeros(B, H)
        v = a.new_zeros(B, H)
        beta = torch.sigmoid(self.beta) if self.spiking else None
        outs = []
        for t in range(L):
            if self.spiking:
                v = beta * v + a[:, t] + self.rec(h)
                h = spike(v - 1.0)
                v = v - h.detach()
            else:
                h = torch.tanh(a[:, t] + self.rec(h))
            outs.append(h)
        hs = torch.stack(outs, 1)
        if rec is not None:
            if self.spiking:
                add_spikes(rec, e, H)
                add_spikes(rec, hs, self.vocab)
                rec["sops"] += hs[:, :-1].sum().item() * H
                rec["updates"] += B * L * (E + H)
            else:
                rec["dense_macs"] += B * L * (E * H + H * H + H * self.vocab)
            rec["tokens"] += B * L
        return self.out(hs)


# ---------------------------------------------------------------- Transformer pair
class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.q, self.k, self.v, self.o = (nn.Linear(D, D) for _ in range(4))
        self.f1, self.f2 = nn.Linear(D, 4 * D), nn.Linear(4 * D, D)

    def forward(self, u):
        B, L, _ = u.shape
        s = self.n1(u)
        q, k, v = (f(s).view(B, L, HEADS, D // HEADS).transpose(1, 2) for f in (self.q, self.k, self.v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        u = u + self.o(a.transpose(1, 2).reshape(B, L, D))
        return u + self.f2(F.gelu(self.f1(self.n2(u))))


class Transformer(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.vocab = vocab
        self.emb, self.pos = nn.Embedding(vocab, D), nn.Embedding(CTX, D)
        self.blocks = nn.ModuleList([Block() for _ in range(LAYERS)])
        self.norm, self.out = nn.LayerNorm(D), nn.Linear(D, vocab)
        for p in (self.emb.weight, self.pos.weight):
            nn.init.normal_(p, std=0.02)

    def forward(self, x, rec=None):
        B, L = x.shape
        u = self.emb(x) + self.pos.weight[:L]
        for b in self.blocks:
            u = b(u)
        if rec is not None:
            seen = (L + 1) / 2                   # keys and values cached; average length attended to
            per = LAYERS * (4 * D * D + 8 * D * D + 2 * D * seen) + D * self.vocab
            rec["dense_macs"] += B * L * per
            rec["tokens"] += B * L
        return self.out(self.norm(u))


class LIF(nn.Module):
    """Acts on (T, ...) input currents; state is carried across the T timesteps."""

    def __init__(self, th=1.0, beta=0.9):
        super().__init__()
        self.th, self.beta = th, beta

    def forward(self, cur):
        v, out = 0.0, []
        for t in range(cur.shape[0]):
            v = self.beta * v + cur[t]
            s = spike(v - self.th)
            v = v - s.detach() * self.th
            out.append(s)
        return torch.stack(out)


class BN(nn.Module):
    def __init__(self, n, scale=1.0):
        super().__init__()
        self.bn = nn.BatchNorm1d(n)
        nn.init.constant_(self.bn.weight, scale)

    def forward(self, x):
        return self.bn(x.reshape(-1, x.shape[-1])).view(x.shape)


class SBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.q, self.k, self.v, self.o = (nn.Linear(D, D, bias=False) for _ in range(4))
        self.f1, self.f2 = nn.Linear(D, 4 * D, bias=False), nn.Linear(4 * D, D, bias=False)
        self.bq, self.bk, self.bv, self.bo = (BN(D) for _ in range(4))
        self.b1, self.b2 = BN(4 * D), BN(D, 0.5)
        self.s_in, self.s_q, self.s_k, self.s_v = LIF(), LIF(), LIF(), LIF()
        self.s_att, self.s_ff, self.s_h = LIF(0.5), LIF(), LIF()

    def forward(self, u, rec=None):
        T, B, L, _ = u.shape
        d = D // HEADS
        s = self.s_in(u)
        q = self.s_q(self.bq(self.q(s)))
        k = self.s_k(self.bk(self.k(s)))
        v = self.s_v(self.bv(self.v(s)))
        qh, kh, vh = (z.view(T, B, L, HEADS, d).transpose(2, 3) for z in (q, k, v))
        mask = torch.tril(torch.ones(L, L))
        a = (qh @ kh.transpose(-1, -2)) * mask             # counts of coinciding spikes
        if DECAY != 1.0:
            back = torch.arange(L)[:, None] - torch.arange(L)[None, :]
            o = ((a * DECAY ** back.clamp(min=0)) @ vh) * 0.25
        else:
            o = (a @ vh) * 0.125
        x = self.s_att(o.transpose(2, 3).reshape(T, B, L, D))
        u = u + self.bo(self.o(x))
        s2 = self.s_ff(u)
        h = self.s_h(self.b1(self.f1(s2)))
        u = u + self.b2(self.f2(h))
        if rec is not None:
            add_spikes(rec, s, 3 * D)
            for z in (q, k, v):
                add_spikes(rec, z, 0)
            add_spikes(rec, x, D)
            add_spikes(rec, s2, 4 * D)
            add_spikes(rec, h, D)
            # score: one accumulate per coinciding (query, key) spike pair;
            # output: one accumulate per active value channel of every pair with a non-zero score
            active_v = vh.sum(-1)                           # (T,B,heads,L)
            rec["attn_sops"] += a.sum().item() + ((a > 0).float() @ active_v.unsqueeze(-1)).sum().item()
            rec["updates"] += T * B * L * (D * 6 + 4 * D)
        return u


class STransformer(nn.Module):
    def __init__(self, vocab, T):
        super().__init__()
        self.vocab, self.T = vocab, T
        self.emb, self.pos = nn.Embedding(vocab, D), nn.Embedding(CTX, D)
        self.blocks = nn.ModuleList([SBlock() for _ in range(LAYERS)])
        self.final = LIF()
        self.out = nn.Linear(D, vocab)
        for p in (self.emb.weight, self.pos.weight):
            nn.init.normal_(p, std=0.5)

    def forward(self, x, rec=None):
        B, L = x.shape
        u = (self.emb(x) + self.pos.weight[:L]).unsqueeze(0).expand(self.T, B, L, D)
        for b in self.blocks:
            u = b(u, rec)
        s = self.final(u)
        if rec is not None:
            add_spikes(rec, s, self.vocab)
            rec["updates"] += self.T * B * L * D
            rec["tokens"] += B * L
        return self.out(s).mean(0) * 4.0


# ---------------------------------------------------------------- training
def make(name, vocab):
    if name in ("lstm", "slstm"):
        return LSTM(vocab, name == "slstm"), 100, 64, 1500, 3e-3
    if name in ("rnn", "rsnn"):
        return RNN(vocab, name == "rsnn"), 100, 64, 1500, 3e-3
    if name == "tf":
        return Transformer(vocab), CTX, 32, 2000, 2e-3
    return STransformer(vocab, int(name[3:])), CTX, 32, 2000, 2e-3


@torch.no_grad()
def evaluate(model, data, seq, limit=None, count=False):
    model.eval()
    n = (len(data) - 1) // seq
    idx = torch.arange(n)[:, None] * seq + torch.arange(seq + 1)
    if limit:
        idx = idx[:limit]
    rec, tot, m = zero_counts(), 0.0, 0
    for b in idx.split(32):
        chunk = data[b]
        logits = model(chunk[:, :-1], rec=rec if count else None)
        tot += F.cross_entropy(logits.reshape(-1, logits.shape[-1]), chunk[:, 1:].reshape(-1), reduction="sum").item()
        m += chunk[:, 1:].numel()
    model.train()
    return tot / m / math.log(2), rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="lstm,slstm,rnn,rsnn,tf,stf1,stf2,stf4")
    ap.add_argument("--scale", type=float, default=1.0, help="multiply the number of training steps")
    a = ap.parse_args()
    tr, va, te, vocab = load(a.data)
    res = {"seed": a.seed, "runs": []}
    for name in a.only.split(","):
        torch.manual_seed(a.seed)
        global WIDE_GRADIENT
        WIDE_GRADIENT = name.startswith("stf")
        model, seq, batch, steps, lr = make(name, vocab)
        steps = max(1, int(steps * a.scale))
        g = torch.Generator().manual_seed(a.seed)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr / 20)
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
            if (step + 1) % 250 == 0:
                print(name, step + 1, f"{loss.item() / math.log(2):.3f} {time.time() - t0:.0f}s", flush=True)
        val = evaluate(model, va, seq, limit=200)[0]
        bpc = evaluate(model, te, seq)[0]
        _, rec = evaluate(model, te, seq, limit=60, count=True)
        n = rec.pop("tokens")
        slots, spikes = rec.pop("slots"), rec.pop("spikes")
        r = {"model": name, "val_bpc": val, "bpc": bpc, "steps": steps,
             "params": sum(p.numel() for p in model.parameters()),
             **{k: v / n for k, v in rec.items()}, "spikes": spikes / n,
             "rate": spikes / slots if slots else None, "seconds": time.time() - t0}
        res["runs"].append(r)
        print(json.dumps(r), flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
        torch.save(model.state_dict(), f"{name}_seed{a.seed}.pt")


if __name__ == "__main__":
    main()
