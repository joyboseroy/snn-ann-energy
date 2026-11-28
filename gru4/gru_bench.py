"""Time the four versions of the recurrent network on one processor core.

  python gru_bench.py check --lib vec --runs runs                      accuracy and counts against PyTorch
  python gru_bench.py time  --lib vec --runs runs --rep 0 --out t_vec_0.json     (repeat with rep 1, 2)

For every network the fastest routine of each matrix is chosen on validation text; timing uses test
text, with all networks interleaved in random order in every round.
"""
import argparse, ctypes as C, glob, json, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "cpu"))
import numpy as np
import torch
from bench import opdict, cops, COp, DENSE, SKIP, EVENT, KNAME
import gru4

FLOAT, ANN, DELTA, SNN = range(4)
WINDOW = 500


class GCount(C.Structure):
    _fields_ = [(n, C.c_double) for n in "bytes ops mac_done ev_x ev_h sops nll chars".split()]


def pad16(v):
    out = np.zeros((len(v) + 15) // 16 * 16 + 64, np.float32)
    out[:len(v)] = v
    return out


def prepare(path, runs, vocab):
    r = json.load(open(path))
    sd = torch.load(os.path.join(runs, r["name"] + ".pt"), weights_only=True)
    g = lambda n: sd[n].numpy().astype(np.float32)
    H = r["H"]
    ops = [opdict(g("gru.weight_ih_l0")), opdict(g("gru.weight_hh_l0")), opdict(g("out.weight"))]
    d = dict(name=r["name"], kind=r["kind"], H=H, T=r["T"], theta=r["theta"], seed=r["seed"], ops=ops,
             py_val=r["val"], py_test=r["test"], params=r["params"],
             bi=pad16(g("gru.bias_ih_l0")), bh=pad16(g("gru.bias_hh_l0")), bo=pad16(g("out.bias")),
             th=pad16(np.zeros(H, np.float32)), gain=1.0, thr=0)
    emb = g("emb.weight")
    ef = np.tanh(emb)
    if r["kind"] == "snn":
        ei = (emb - g("th_e") >= 0).astype(np.int8)
        d["th"] = pad16(g("th_h"))
        d["gain"] = float(sd["gain"]) / 3.0
    else:
        ei = np.clip(np.round(torch.tanh(sd["emb.weight"]).numpy() * 127), -127, 127).astype(np.int8)
    d["emb_i"] = np.ascontiguousarray(ei)
    d["emb_f"] = np.ascontiguousarray(ef.astype(np.float32))
    if r["theta"] is not None:
        d["thr"] = int(math.floor(r["theta"] * 127))
    d["c"] = cops(d["ops"])
    return d


class Lib:
    def __init__(self, name):
        self.name = name
        L = C.CDLL(os.path.join(HERE, f"libgru_{name}.so"))
        i, p, f = C.c_int, C.c_void_p, C.c_float
        L.gru_run.restype = C.c_double
        L.gru_run.argtypes = [p, i, i, i, p, p, p, p, p, p, p, f, i, i, p, p, p]
        self.L = L

    def run(self, m, text, n, mode, kern, count=False):
        k = np.asarray(kern, np.int32)
        pred = np.zeros(n, np.int32)
        cnt = GCount() if count else None
        ns = self.L.gru_run(m["c"], mode, n, WINDOW, text.ctypes.data, m["emb_i"].ctypes.data,
                            m["emb_f"].ctypes.data, m["bi"].ctypes.data, m["bh"].ctypes.data,
                            m["bo"].ctypes.data, m["th"].ctypes.data, m["gain"], m["T"], m["thr"],
                            k.ctypes.data, pred.ctypes.data, None if cnt is None else C.addressof(cnt))
        res = {"ns": ns / n}
        if count:
            res.update({f: getattr(cnt, f) / cnt.chars for f in "bytes ops mac_done ev_x ev_h sops".split()})
            res["bpc"] = cnt.nll / cnt.chars / math.log(2)
        return res


def options(libname, m, mode, layer):
    if mode == ANN:
        return [DENSE, EVENT]
    if mode == DELTA:
        return [DENSE, EVENT]
    if libname == "vec":
        return [DENSE, SKIP, EVENT]
    return [DENSE, EVENT]


def choose(lib, m, mode, text):
    kern = [DENSE] * 3
    for layer in range(3):
        t = {}
        for k in options(lib.name, m, mode, layer):
            trial = kern[:layer] + [k] + kern[layer + 1:]
            t[k] = min(lib.run(m, text, 600, mode, trial)["ns"] for _ in range(5))
        kern[layer] = min(t, key=t.get)
    return kern


def texts(data):
    _, va, te, vocab = gru4.load(data)
    out = []
    for d in (va, te):
        n = (len(d) - 1) // WINDOW * WINDOW
        out.append((np.ascontiguousarray(d.numpy().astype(np.int32)), n))
    return out, vocab


def load_models(runs, vocab, pattern):
    paths = sorted(p for p in glob.glob(os.path.join(runs, "*.json")) if pattern in os.path.basename(p))
    return [prepare(p, runs, vocab) for p in paths]


MODE = {"ann": ANN, "delta": DELTA, "snn": SNN}


def check(lib, models, data):
    (va, te), vocab = texts(data)
    rows = []
    for m in models:
        mode = MODE[m["kind"]]
        ref = None
        kernsets = [[DENSE] * 3, [EVENT] * 3] + ([[SKIP] * 3] if lib.name == "vec" and mode == SNN else []) + \
                   [[EVENT, DENSE, EVENT]]
        for k in kernsets:
            r = lib.run(m, te[0], te[1], mode, k, count=True)
            if ref is None:
                ref = r
            for f in ("bpc", "ops", "sops", "ev_x", "ev_h"):
                assert abs(r[f] - ref[f]) <= 1e-9 * max(1, abs(ref[f])), (m["name"], k, f, r[f], ref[f])
        py = m["py_test"]
        line = dict(name=m["name"], bpc_c=ref["bpc"], bpc_py=py["bpc"])
        if mode == SNN:
            line.update(sops_c=ref["sops"], sops_py=py["sops"])
        if mode == DELTA:
            line.update(ev_x_c=ref["ev_x"], ev_x_py=py["changes_x"], ev_h_c=ref["ev_h"], ev_h_py=py["changes_h"])
        if mode == ANN:
            f = lib.run(m, te[0], te[1], FLOAT, [DENSE] * 3, count=True)
            line["bpc_float_c"] = f["bpc"]
        rows.append(line)
        print(json.dumps(line), flush=True)
    return rows


def timing(lib, models, data, rep, rounds, n, out):
    (va, te), vocab = texts(data)
    rng = np.random.default_rng(rep)
    os.sched_setaffinity(0, {0})
    jobs = []
    t0 = time.time()
    for m in models:
        mode = MODE[m["kind"]]
        best = choose(lib, m, mode, va[0])
        variants = [("best", mode, best)]
        if m["kind"] == "ann":
            variants += [("dense", ANN, [DENSE] * 3), ("float", FLOAT, [DENSE] * 3)]
        else:
            variants += [("dense", mode, [DENSE] * 3)]
        for v, md, k in variants:
            jobs.append(dict(m=m, variant=v, mode=md, kern=k))
    print("kernels chosen", f"{time.time() - t0:.0f}s", flush=True)
    ts = [[] for _ in jobs]
    for r in range(rounds):
        for j in rng.permutation(len(jobs)):
            q = jobs[j]
            ts[j].append(lib.run(q["m"], te[0], n, q["mode"], q["kern"])["ns"])
        print("round", r, f"{time.time() - t0:.0f}s", flush=True)
    res = []
    for q, t in zip(jobs, ts):
        m = q["m"]
        c = lib.run(m, te[0], te[1], q["mode"], q["kern"], count=True)
        c.pop("ns")
        res.append(dict(name=m["name"], kind=m["kind"], H=m["H"], T=m["T"], theta=m["theta"], seed=m["seed"],
                        variant=q["variant"], kern=[KNAME[k] for k in q["kern"]], params=m["params"],
                        ns=float(np.median(t)), q25=float(np.percentile(t, 25)), q75=float(np.percentile(t, 75)),
                        val_bpc=m["py_val"]["bpc"], **c))
    json.dump({"lib": lib.name, "rep": rep, "rounds": rounds, "chars": n, "rows": res}, open(out, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["check", "time"])
    ap.add_argument("--lib", choices=["vec", "sc"], required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--data", default=os.path.join(HERE, "input.txt"))
    ap.add_argument("--match", default="", help="only networks whose file name contains this")
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=11)
    ap.add_argument("--chars", type=int, default=3000)
    ap.add_argument("--out")
    a = ap.parse_args()
    torch.set_num_threads(1)
    _, vocab = texts(a.data)
    models = load_models(a.runs, vocab, a.match)
    lib = Lib(a.lib)
    if a.stage == "check":
        rows = check(lib, models, a.data)
        if a.out:
            json.dump(rows, open(a.out, "w"), indent=1)
    else:
        timing(lib, models, a.data, a.rep, a.rounds, a.chars, a.out)
