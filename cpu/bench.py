"""Run matched non-spiking and spiking networks on one processor core and time them.

  python bench.py prepare                      build 8-bit versions of every network (models.pkl)
  python bench.py small                        add the narrower conventional networks
  python bench.py run --lib vec --rep 0 --out res_cpu_vec_0.json      (repeat with rep 1, 2)
  python bench.py run --lib sc  --rep 0 --out res_cpu_sc_0.json

Order inside "run": (1) pick the fastest kernel of each layer on validation images, (2) time a
sweep with random spikes at chosen activity levels, (3) fit a cost model to the sweep only and
write its predictions for the real spiking networks to a file, (4) time the real networks.
"""
import argparse, ctypes as C, json, os, pickle, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np

DENSE, SKIP, EVENT = 0, 1, 2
ANN_INT, ANN_FLOAT, SNN_DIRECT, SNN_RATE, SNN_CONV = range(5)
KNAME = {0: "dense", 1: "skip", 2: "event"}
BUF, MAXL = 16384, 4
SEEDS = (0, 1, 2)


# ----------------------------------------------------------------------------- operators
def opdict(W, conv=None, bias=None):
    """W: (outputs per position, inputs per position) float array.
    conv: (h, w, cin, k, stride, pad) or None."""
    W = np.asarray(W, np.float32)
    nout, patch = W.shape
    np_ = (nout + 15) // 16 * 16
    ng = (patch + 3) // 4
    s = np.maximum(np.abs(W).max(1), 1e-12) / 127
    q = np.clip(np.round(W / s[:, None]), -127, 127).astype(np.int8)
    Wp = np.zeros((np_, ng * 4), np.int8)
    Wp[:nout, :patch] = q
    blocks = Wp.reshape(np_ // 16, 16, ng, 4).transpose(0, 2, 1, 3)      # [block][group][16][4]
    parts, b0 = [], 0
    for N in (16, 8, 4, 2, 1):                       # chunks of N blocks, stored [group][N][64]
        while np_ // 16 - b0 >= N and (N == 16 or True):
            parts.append(blocks[b0:b0 + N].transpose(1, 0, 2, 3).ravel())
            b0 += N
            if N != 16:
                break
    pack = np.concatenate(parts)
    col = np.concatenate([Wp[:, :patch].T.ravel(), np.zeros(64, np.int8)])    # padded at the end
    row = Wp[:, :patch].copy()
    fcol = np.zeros((ng * 4, np_), np.float32)
    fcol[:patch, :nout] = W.T
    scale = np.zeros(np_, np.float32)
    scale[:nout] = s
    colsum = Wp.astype(np.int32).sum(1).astype(np.int32)
    b = None
    if bias is not None:
        b = np.zeros(np_, np.float32)
        b[:nout] = bias
    if conv:
        h, w, cin, k, stride, pad = conv
        oh, ow = (h + 2 * pad - k) // stride + 1, (w + 2 * pad - k) // stride + 1
        assert patch == k * k * cin
        geo = (1, h * w * cin, nout, np_, h, w, cin, k, stride, pad, oh, ow, patch, ng)
    else:
        geo = (0, patch, nout, np_, 1, 1, 1, 1, 1, 0, 1, 1, patch, ng)
    return dict(geo=geo, pack=np.ascontiguousarray(pack), col=np.ascontiguousarray(col),
                row=np.ascontiguousarray(row), fcol=np.ascontiguousarray(fcol), scale=scale,
                colsum=colsum, bias=b)


def ff_ops(kind, Ws):
    """PyTorch weights -> operators with channel-last (HWC) layout."""
    Ws = [np.asarray(w, np.float32) for w in Ws]
    if kind == "mlp":
        return [opdict(w) for w in Ws]
    ops = []
    c1, c2 = Ws[0].shape[0], Ws[1].shape[0]
    for w, conv in ((Ws[0], (28, 28, 1, 5, 2, 2)), (Ws[1], (14, 14, c1, 3, 2, 1))):
        cout = w.shape[0]
        ops.append(opdict(w.transpose(0, 2, 3, 1).reshape(cout, -1), conv))
    w = Ws[2].reshape(Ws[2].shape[0], c2, 7, 7).transpose(0, 2, 3, 1).reshape(Ws[2].shape[0], -1)
    return ops + [opdict(w), opdict(Ws[3])]


class COp(C.Structure):
    _fields_ = [(n, C.c_int) for n in "conv nin nout np h w cin k stride pad oh ow patch ng".split()] + \
               [(n, C.c_void_p) for n in "pack col row fcol scale colsum bias".split()]


class Count(C.Structure):
    _fields_ = [("sops", C.c_double), ("updates", C.c_double), ("analog", C.c_double),
                ("in_nz", C.c_double * 8), ("calls", C.c_double * 8)]


_keep = {}


def aligned(a):
    """A copy of a that starts on a 64-byte boundary (kept alive for the C code)."""
    if id(a) not in _keep:
        raw = np.zeros(a.nbytes + 128, np.uint8)
        off = (-raw.ctypes.data) % 64
        view = raw[off:off + a.nbytes].view(a.dtype).reshape(a.shape)
        view[...] = a
        _keep[id(a)] = (a, view)
    return _keep[id(a)][1]


def cops(ops):
    arr = (COp * len(ops))()
    for i, o in enumerate(ops):
        arr[i] = COp(*o["geo"], *[None if o[n] is None else aligned(o[n]).ctypes.data
                                  for n in ("pack", "col", "row", "fcol", "scale", "colsum", "bias")])
    return arr


def dense_macs(m):
    total = 0
    for o in m["ops"]:
        conv, nin, nout, np_, h, w, cin, k, stride, pad, oh, ow, patch, ng = o["geo"]
        if conv:
            ny = sum(0 <= iy + pad - y * stride < k for iy in range(h) for y in range(oh))
            nx = sum(0 <= ix + pad - x * stride < k for ix in range(w) for x in range(ow))
            total += ny * nx * cin * nout
        else:
            total += nin * nout
    if m["type"] == "rec":                          # three matrices, used at each of 28 rows
        total *= 28
    return total


class Lib:
    def __init__(self, name):
        self.name = name
        L = C.CDLL(os.path.join(HERE, f"lib{name}.so"))
        L.ff_run.restype = L.rec_run.restype = C.c_double
        i, f, p = C.c_int, C.c_float, C.c_void_p
        L.ff_run.argtypes = [p, i, i, i, f, i, p, p, p, p, p, i, p, p]
        L.rec_run.argtypes = [p, i, i, i, f, i, p, p, p, p, i, p, p]
        self.L = L

    def kernels(self):
        return [DENSE, SKIP, EVENT] if self.name == "vec" else [DENSE, EVENT]

    def run(self, m, split, n, kern, forced=None, count=False, T=None):
        pix = m_data[split][0]
        pred = np.zeros(n, np.int32)
        cnt = Count() if count else None
        k = np.asarray(kern, np.int32)
        fp, nf = (None, 1) if forced is None else (forced.ctypes.data, forced.shape[0])
        arr = cops(m["ops"])
        T = m["T"] if T is None else T
        cp = None if cnt is None else C.addressof(cnt)
        if m["type"] == "ff":
            rate = m["rate"][split].ctypes.data if m["mode"] == SNN_RATE else None
            inv = np.asarray(m.get("inv", [1] * 4), np.float32)
            ns = self.L.ff_run(arr, len(m["ops"]), m["mode"], T, 0.9, n, pix.ctypes.data, rate,
                               inv.ctypes.data, k.ctypes.data, fp, nf, pred.ctypes.data, cp)
        else:
            th = m.get("th")
            ns = self.L.rec_run(arr, m["lstm"], m["mode"], T, 0.5, n, pix.ctypes.data,
                                None if th is None else th.ctypes.data, k.ctypes.data, fp, nf,
                                pred.ctypes.data, cp)
        res = {"ns": ns / n, "acc": float((pred == m_data[split][1][:n]).mean())}
        if count:
            res.update(sops=cnt.sops / n, updates=cnt.updates / n, analog=cnt.analog / n)
        return res


m_data = {}


def load_data():
    import vision
    tr, va, te = vision.load()
    for name, d in (("val", va), ("test", te)):
        pix = np.ascontiguousarray(np.round(d[0].numpy() * 255).astype(np.uint8))
        m_data[name] = (pix, d[1].numpy().astype(np.int32))
    return tr, va, te


# ----------------------------------------------------------------------------- prepare
def prepare():
    import torch
    import vision, rowrnn
    from quant8 import quantise_weights, qweight
    torch.set_num_threads(1)
    tr, va, te = load_data()
    summary = json.load(open(os.path.join(HERE, "../out/summary.json")))["vision"]
    models = []

    def rate_spikes(d, T):
        g = torch.Generator().manual_seed(99)
        x = d[0]
        return np.ascontiguousarray(np.stack(
            [(torch.rand(x.shape, generator=g) < x).numpy().astype(np.uint8) for _ in range(T)], 1))

    for seed in SEEDS:
        ref = json.load(open(os.path.join(HERE, f"../res_vision_{seed}.json")))["runs"]
        for kind in ("mlp", "cnn"):
            torch.manual_seed(seed)
            ann = vision.ANN(kind)
            vision.train(ann, tr, va, 20, seed, 1e-3)
            acc = vision.accuracy(ann, te)
            want = [r for r in ref if r["arch"] == kind and r["model"] == "ann"][0]["acc"]
            assert abs(acc - want) < 1e-6
            Wf = [l.weight.detach().numpy().copy() for l in ann.L]
            # 8-bit activation steps from the largest value seen on training images
            x, inv = tr[0][:1000], []
            with torch.no_grad():
                if kind == "cnn":
                    x = x.view(-1, 1, 28, 28)
                for l in ann.L[:-1]:
                    x = torch.relu(vision.apply(l, x))
                    inv.append(255 / x.max().item())
            base = dict(arch=kind, seed=seed, type="ff", T=1, ops=ff_ops(kind, Wf))
            models.append(dict(base, method="ann", mode=ANN_INT, inv=inv + [1], ref_acc=acc,
                               val_acc=vision.accuracy(ann, va)))
            chosen = {e["method"]: [p for p in e["per"] if p["seed"] == seed][0]
                      for e in summary if e["arch"] == kind}
            c = chosen["converted"]
            Wc = [qweight(w) for w in vision.normalise(ann, tr)]
            r = vision.run_converted(kind, Wc, te, [c["T"]])[0]
            models.append(dict(arch=kind, seed=seed, type="ff", method="converted", mode=SNN_CONV,
                               T=c["T"], ops=ff_ops(kind, [w.numpy() for w in vision.normalise(ann, tr)]),
                               ref_acc=r["acc"], ref_sops=r["sops"], float_acc=c["acc"]))
            for coding in ("rate", "direct"):
                c = chosen[coding]
                torch.manual_seed(seed)
                m = vision.SNN(kind, c["T"], coding)
                vision.train(m, tr, va, 20, seed, 1e-3)
                assert abs(vision.accuracy(m, te) - c["acc"]) < 1e-6
                W = [l.weight.detach().numpy().copy() for l in m.L]
                quantise_weights(m)
                d = dict(arch=kind, seed=seed, type="ff", method=coding, T=c["T"], ops=ff_ops(kind, W),
                         mode=SNN_RATE if coding == "rate" else SNN_DIRECT, float_acc=c["acc"],
                         ref_acc=vision.accuracy(m, te), ref_sops=vision.count(m, te)["sops"])
                if coding == "rate":
                    d["rate"] = {"val": rate_spikes(va, c["T"]), "test": rate_spikes(te, c["T"])}
                models.append(d)
            print(kind, seed, "done", flush=True)
        for kind in ("rnn", "lstm"):
            runs = json.load(open(os.path.join(HERE, f"res_row_{kind}_{seed}.json")))
            a = [r for r in runs if not r["spiking"]][0]
            pick = [r for r in runs if r["spiking"]][0]
            met = pick["val"] >= a["val"] - 0.01 - 1e-9
            for spiking, rr in ((False, a), (True, pick)):
                k = rr.get("steps", 1)
                name = "ann" if not spiking else ("snn" if k == 1 else f"snn{k}")
                sd = torch.load(os.path.join(HERE, f"row_{kind}_{name}_seed{seed}.pt"))
                g = lambda n: sd[n].numpy().copy()
                ops = [opdict(g("inp.weight"), bias=g("inp.bias") if kind == "lstm" else None),
                       opdict(g("rec.weight")), opdict(g("out.weight"))]
                d = dict(arch=kind, seed=seed, type="rec", lstm=int(kind == "lstm"), ops=ops,
                         method="direct" if spiking else "ann", mode=SNN_DIRECT if spiking else ANN_INT,
                         T=k, val_acc=rr["val"], met=met if spiking else None)
                net = rowrnn.RowNet(kind, spiking, k)
                net.load_state_dict(sd)
                assert abs(rowrnn.acc(net, te) - rr["acc"]) < 1e-6
                if spiking:
                    if kind == "lstm":
                        d["th"] = np.zeros(144, np.float32)
                        d["th"][:128] = g("th")
                    d["float_acc"] = rr["acc"]
                    with torch.no_grad():
                        net.inp.weight.copy_(qweight(net.inp.weight))
                        net.rec.weight.copy_(qweight(net.rec.weight))
                        net.out.weight.copy_(qweight(net.out.weight))
                        rec = dict(sops=0.0, analog=0.0, spikes=0.0, slots=0.0)
                        net(te[0], record=rec)
                    d["ref_acc"] = rowrnn.acc(net, te)
                    d["ref_sops"] = rec["sops"] / len(te[0])
                else:
                    d["ref_acc"] = rr["acc"]
                models.append(d)
            print(kind, seed, "within one point on validation:", met, flush=True)
    pickle.dump(models, open(os.path.join(HERE, "models.pkl"), "wb"))
    print("saved", len(models))


WIDTHS = {"mlp": (32, 64, 128, 160, 192),            # ascending: the smallest that qualifies is used
          "cnn": ((4, 8, 32), (8, 16, 64), (12, 24, 96), (14, 28, 112)),
          "rnn": (16, 32, 64, 96, 128, 192), "lstm": (16, 32, 48, 64, 96)}


def small():
    """Control: narrower conventional networks of the same four types, added to models.pkl."""
    import torch
    import torch.nn as nn
    import vision, rowrnn, small_ann
    torch.set_num_threads(1)
    tr, va, te = load_data()
    path = os.path.join(HERE, "models.pkl")
    models = [m for m in pickle.load(open(path, "rb")) if m["method"] != "small"]
    for seed in SEEDS:
        for kind in ("mlp", "cnn"):
            for rank, wd in enumerate(WIDTHS[kind]):
                torch.manual_seed(seed)
                ann = vision.ANN(kind)
                if kind == "mlp":
                    ann.L = nn.ModuleList([nn.Linear(784, wd, bias=False), nn.Linear(wd, wd, bias=False),
                                           nn.Linear(wd, 10, bias=False)])
                else:
                    a, c, h = wd
                    ann.L = nn.ModuleList([nn.Conv2d(1, a, 5, 2, 2, bias=False),
                                           nn.Conv2d(a, c, 3, 2, 1, bias=False),
                                           nn.Linear(c * 49, h, bias=False), nn.Linear(h, 10, bias=False)])
                vision.train(ann, tr, va, 20, seed, 1e-3)
                x, inv = tr[0][:1000], []
                with torch.no_grad():
                    if kind == "cnn":
                        x = x.view(-1, 1, 28, 28)
                    for l in ann.L[:-1]:
                        x = torch.relu(vision.apply(l, x))
                        inv.append(255 / x.max().item())
                W = [l.weight.detach().numpy().copy() for l in ann.L]
                models.append(dict(arch=kind, seed=seed, type="ff", T=1, method="small", rank=rank,
                                   width=wd, mode=ANN_INT, ops=ff_ops(kind, W), inv=inv + [1],
                                   ref_acc=vision.accuracy(ann, te),
                                   params=sum(w.size for w in W)))
        for kind in ("rnn", "lstm"):
            for rank, H in enumerate(WIDTHS[kind]):
                sd = torch.load(os.path.join(HERE, f"row_{kind}_small{H}_seed{seed}.pt"))
                g = lambda n: sd[n].numpy().copy()
                ops = [opdict(g("inp.weight"), bias=g("inp.bias") if kind == "lstm" else None),
                       opdict(g("rec.weight")), opdict(g("out.weight"))]
                net = small_ann.Small(kind, H)
                net.load_state_dict(sd)
                models.append(dict(arch=kind, seed=seed, type="rec", lstm=int(kind == "lstm"), ops=ops,
                                   method="small", rank=rank, width=H, mode=ANN_INT, T=1,
                                   ref_acc=rowrnn.acc(net, te),
                                   params=sum(p.numel() for p in net.parameters())))
        print("small", seed, flush=True)
    pickle.dump(models, open(path, "wb"))


# ----------------------------------------------------------------------------- run
def choose(lib, m, forced=None, n=80, T=None):
    """Fastest kernel for each layer, one layer at a time, on validation images."""
    nl = len(m["ops"])
    kern = [DENSE] * nl
    for l in range(nl):
        options = lib.kernels()
        if m["type"] == "rec" and m["mode"] == ANN_INT and l > 0:
            options = [DENSE, EVENT]                 # signed values: no block skipping
        times = {}
        for k in options:
            trial = kern[:l] + [k] + kern[l + 1:]
            times[k] = min(lib.run(m, "val", n, trial, forced=forced, T=T)["ns"] for _ in range(7))
        kern[l] = min(times, key=times.get)
    return kern


def timed(lib, jobs, rounds, rng):
    """jobs: list of dicts with m, kern, n, forced, T. Rounds are interleaved in random order."""
    ts = [[] for _ in jobs]
    for r in range(rounds):
        for j in rng.permutation(len(jobs)):
            q = jobs[j]
            ts[j].append(lib.run(q["m"], "test", q["n"], q["kern"], forced=q.get("forced"), T=q.get("T"))["ns"])
    return [dict(ns=float(np.median(t)), q25=float(np.percentile(t, 25)), q75=float(np.percentile(t, 75)))
            for t in ts]


def run(libname, out, rep=0):
    from scipy.optimize import least_squares
    load_data()
    models = pickle.load(open(os.path.join(HERE, "models.pkl"), "rb"))
    lib = Lib(libname)
    rng = np.random.default_rng(rep)
    os.sched_setaffinity(0, {0})
    get = lambda a, s, meth: [m for m in models if m["arch"] == a and m["seed"] == s and m["method"] == meth][0]
    res = {"lib": libname, "nets": [], "sweep": [], "fit": {}, "checks": []}
    nimg = 300 if libname == "vec" else 100
    t0 = time.time()

    # 1. kernels, and checks that every kernel gives the same answers
    for m in models:
        m["kern"] = choose(lib, m)
        nl = len(m["ops"])
        ref = lib.run(m, "test", 1000, [DENSE] * nl, count=True)
        for k in lib.kernels()[1:] + [None]:
            kk = m["kern"] if k is None else [k] * nl
            r = lib.run(m, "test", 1000, kk, count=True)
            assert r["acc"] == ref["acc"] and abs(r["sops"] - ref["sops"]) < 1e-6, (m["arch"], m["method"], k, r, ref)
        assert abs(ref["acc"] - m["ref_acc"]) < 0.011, (m["arch"], m["seed"], m["method"], ref["acc"], m["ref_acc"])
        m["counts"] = ref
        m["val_c"] = lib.run(m, "val", 500, m["kern"])["acc"]
        res["checks"].append(dict(arch=m["arch"], seed=m["seed"], method=m["method"], acc_c=ref["acc"],
                                  acc_ref=m["ref_acc"], sops_c=ref["sops"], sops_ref=m.get("ref_sops")))
    print("kernels chosen and checked", f"{time.time() - t0:.0f}s", flush=True)

    for m in models:
        if m["method"] in ("converted", "rate", "direct"):
            same = [c for c in models if c["arch"] == m["arch"] and c["seed"] == m["seed"]]
            cands = sorted((c for c in same if c["method"] == "small"), key=lambda c: c["rank"])
            cands += [c for c in same if c["method"] == "ann"]
            ok = [c for c in cands if c["val_c"] >= m["val_c"] - 1e-9]
            m["equal"] = ok[0] if ok else None

    # 2. sweep with random spikes, seed 0 weights
    levels = [0.005, 0.01, 0.02, 0.035, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]
    for arch in ("mlp", "cnn", "rnn", "lstm"):
        ann = get(arch, 0, "ann")
        base = get(arch, 0, "direct")
        jobs, meta = [dict(m=ann, kern=ann["kern"], n=nimg)], [None]
        for T in (1, 4):
            for p in levels:
                forced = np.ascontiguousarray(
                    (np.random.default_rng(int(p * 1000) + T).random((64, MAXL, BUF)) < p).astype(np.uint8))
                kern = choose(lib, base, forced=forced, n=40, T=T)
                c = lib.run(base, "test", 300, kern, forced=forced, T=T, count=True)
                jobs.append(dict(m=base, kern=kern, n=nimg if T == 1 else nimg // 2, forced=forced, T=T))
                steps = T if arch in ("mlp", "cnn") else 28 * T
                meta.append(dict(arch=arch, T=T, steps=steps, p=p, sops=c["sops"], updates=c["updates"],
                                 analog=c["analog"], kern=kern))
        times = timed(lib, jobs, 11, rng)
        M = dense_macs(ann)
        for q, tm in zip(meta[1:], times[1:]):
            res["sweep"].append(dict(q, **tm, ann_ns=times[0]["ns"], M=M, ratio=tm["ns"] / times[0]["ns"],
                                     r=q["sops"] / M))
        # 3. cost model fitted to the sweep only:  t = c + a*steps + min(b*sops, d*steps)
        pts = [x for x in res["sweep"] if x["arch"] == arch]
        S = np.array([x["sops"] for x in pts]); N = np.array([x["steps"] for x in pts])
        t = np.array([x["ns"] for x in pts])
        f = lambda z: np.log((z[0] + z[1] * N + np.minimum(z[2] * S, z[3] * N)) / t)
        z0 = [t.min() / 2, t.min() / N.max(), 0.1, t.max() / N.max()]
        z = least_squares(f, z0, bounds=([0] * 4, [np.inf] * 4), loss="soft_l1", f_scale=0.1,
                          x_scale=np.maximum(z0, 1e-3)).x
        res["fit"][arch] = dict(c=z[0], a=z[1], b=z[2], d=z[3], ann_ns=times[0]["ns"], M=M,
                                mean_abs_err=float(np.mean(np.abs(np.expm1(f(z))))))
        print("sweep", arch, res["fit"][arch], f"{time.time() - t0:.0f}s", flush=True)
    preds = []
    for m in models:
        if m["method"] in ("ann", "small"):
            continue
        z = res["fit"][m["arch"]]
        steps = m["T"] if m["type"] == "ff" else 28 * m["T"]
        preds.append(dict(arch=m["arch"], seed=m["seed"], method=m["method"],
                          pred_ns=z["c"] + z["a"] * steps + min(z["b"] * m["counts"]["sops"], z["d"] * steps)))
    json.dump(preds, open(out.replace(".json", "_predictions.json"), "w"), indent=1)

    # 4. time the real networks
    for arch in ("mlp", "cnn", "rnn", "lstm"):
        jobs, meta = [], []
        for m in [m for m in models if m["arch"] == arch and m["method"] != "small"]:
            nl = len(m["ops"])
            slow = m["T"] >= 8
            n = nimg // 3 if slow else nimg
            variants = [("best", m, m["kern"]), ("dense", m, [DENSE] * nl)]
            if m["method"] == "ann":
                variants.append(("float", dict(m, mode=ANN_FLOAT), [DENSE] * nl))
            for v, mm, k in variants:
                jobs.append(dict(m=mm, kern=k, n=n))
                eq = m.get("equal")
                meta.append(dict(arch=arch, seed=m["seed"], method=m["method"], variant=v, T=m["T"],
                                 val=m["val_c"], equal=None if eq is None else
                                 dict(method=eq["method"], width=eq.get("width")),
                                 kern=[KNAME[i] for i in k], acc=m["counts"]["acc"], sops=m["counts"]["sops"],
                                 updates=m["counts"]["updates"], analog=m["counts"]["analog"],
                                 M=dense_macs(m) if m["method"] == "ann" else None, met=m.get("met")))
        extra = {}
        for m in [m for m in models if m["arch"] == arch and m.get("equal") is not None]:
            extra[id(m["equal"])] = m["equal"]
        for e in extra.values():
            if e["method"] == "small":                      # the full-width net is already timed
                jobs.append(dict(m=e, kern=e["kern"], n=nimg))
                meta.append(dict(arch=arch, seed=e["seed"], method="small", variant="best", T=1,
                                 width=e["width"], kern=[KNAME[i] for i in e["kern"]],
                                 acc=e["counts"]["acc"], val=e["val_c"], params=e["params"],
                                 sops=e["counts"]["sops"], updates=0.0, analog=0.0, M=dense_macs(e),
                                 met=None))
        for q, tm in zip(meta, timed(lib, jobs, 21, rng)):
            if q["variant"] == "float":
                q["acc"] = lib.run(dict(get(arch, q["seed"], "ann"), mode=ANN_FLOAT), "test", 1000,
                                   [DENSE] * 4)["acc"]
            res["nets"].append(dict(q, **tm))
        print("timed", arch, f"{time.time() - t0:.0f}s", flush=True)
        json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prepare", "small", "run"])
    ap.add_argument("--lib", choices=["vec", "sc"])
    ap.add_argument("--out")
    ap.add_argument("--rep", type=int, default=0, help="seed of the random timing order")
    a = ap.parse_args()
    if a.stage == "run":
        run(a.lib, a.out, a.rep)
    else:
        prepare() if a.stage == "prepare" else small()
