"""Short validation-only comparison of spiking Transformer settings (seed 0, 2 timesteps, 700 steps).

variants: base, th (lower thresholds), bn (extra normalisation), thbn, wide (wider training gradient),
          widebn, widedecay (wider gradient and earlier positions weighted down; used in the paper)

Usage: python tune_stf.py --data input.txt --variant widedecay
"""
import argparse, json
import torch, torch.nn as nn, torch.nn.functional as F
import lang


def build(variant, vocab, T):
    lang.WIDE_GRADIENT = variant.startswith("wide")
    lang.DECAY = 0.5 if "decay" in variant else 1.0
    m = lang.STransformer(vocab, T)
    if variant in ("th", "thbn"):
        for mod in m.modules():
            if isinstance(mod, lang.LIF):
                mod.th = min(mod.th, 0.5)
        with torch.no_grad():
            m.emb.weight *= 2.0
            m.pos.weight *= 2.0
    if variant in ("bn", "thbn", "widebn"):
        for b in m.blocks:
            b.s_att = nn.Sequential(lang.BN(lang.D), lang.LIF(0.5 if variant == "thbn" else 1.0))
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--steps", type=int, default=700)
    ap.add_argument("--lr", type=float, default=2e-3)
    a = ap.parse_args()
    tr, va, _, vocab = lang.load(a.data)
    torch.manual_seed(0)
    model = build(a.variant, vocab, 2)
    g = torch.Generator().manual_seed(0)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, eta_min=a.lr / 20)
    for _ in range(a.steps):
        s = torch.randint(0, len(tr) - lang.CTX - 1, (32,), generator=g)
        c = tr[s[:, None] + torch.arange(lang.CTX + 1)]
        loss = F.cross_entropy(model(c[:, :-1]).reshape(-1, vocab), c[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sch.step()
    val = lang.evaluate(model, va, lang.CTX, limit=200)[0]
    print(json.dumps({"variant": a.variant, "steps": a.steps, "val_bpc": val}), flush=True)


if __name__ == "__main__":
    main()
