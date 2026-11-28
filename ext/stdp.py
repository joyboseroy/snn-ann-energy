"""Unsupervised learning on the 5,000-digit set: spike-timing-dependent plasticity (STDP) against a
conventional winner-take-all learner of the same shape (784 inputs, N units, one weight matrix).

stdp : Poisson input spikes over T steps; leaky integrate-and-fire units with adaptive thresholds;
       at most one unit fires per step and resets all of them (lateral inhibition); the firing unit's
       weights move towards the recent input trace (post-spike-triggered STDP) and are renormalised
       after each image. Simplified from Diehl and Cook (2015).
comp : online competitive learning on unit-length images (spherical k-means) with the same N, the
       same number of passes and a usage penalty that plays the part of the adaptive threshold.

After training, each unit is labelled from the training images (stdp: the class with the largest mean
response; comp: the majority class of the images it wins). Both are tested on the same images.
Operations are counted per test image.

Usage: python stdp.py stdp --units 100 --T 100 --pmax 0.2 --seed 0 --out runs/x.json
       python stdp.py comp --units 100 --lr 0.05 --conscience 0.0 --seed 0 --out runs/y.json
"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np
import vision

TRACE = float(np.exp(-1 / 20))    # input trace, time constant 20 steps
BETA = float(np.exp(-1 / 100))    # membrane leak, time constant 100 steps
ADAPT = float(np.exp(-1 / 1e5))   # threshold adaptation decays very slowly
WSUM = 78.4                       # sum of each unit's incoming weights
WMAX = 1.0


def data():
    out = []
    for x, y in vision.load():
        out.append((x.numpy().reshape(len(y), 784).astype(np.float32), y.numpy()))
    return out


class STDPNet:
    def __init__(self, n, rng, eta=0.01, theta0=20.0, theta_plus=0.05, x_tar=0.4):
        self.n, self.rng, self.eta, self.theta0, self.theta_plus, self.x_tar = n, rng, eta, theta0, theta_plus, x_tar
        self.W = rng.uniform(0.0, 0.3, (n, 784)).astype(np.float32)
        self.normalise(np.arange(n))
        self.a = np.zeros(n, np.float32)

    def normalise(self, which):
        self.W[which] *= (WSUM / self.W[which].sum(1, keepdims=True))

    def present(self, spikes, learn):
        """spikes: (T, 784) boolean. Returns spike count per unit, input spikes, learning updates."""
        v = np.zeros(self.n, np.float32)
        x = np.zeros(784, np.float32)
        count = np.zeros(self.n, np.int64)
        nin, nlearn, fired_units = 0, 0, set()
        for s in spikes:
            idx = np.flatnonzero(s)
            nin += len(idx)
            if learn:
                x *= TRACE
                x[idx] = 1.0
                self.a *= ADAPT
            v *= BETA
            if len(idx):
                v += self.W[:, idx].sum(1)
            over = v - (self.theta0 + self.a)
            j = int(over.argmax())
            if over[j] >= 0:
                count[j] += 1
                if learn:
                    self.W[j] += self.eta * (x - self.x_tar) * (WMAX - self.W[j]).clip(0)  # soft upper bound
                    np.clip(self.W[j], 0.0, WMAX, out=self.W[j])
                    self.a[j] += self.theta_plus
                    nlearn += 784
                    fired_units.add(j)
                v[:] = 0.0
        if learn and fired_units:
            which = np.fromiter(fired_units, int)
            self.normalise(which)
            nlearn += 784 * len(which)
        return count, nin, nlearn


def label_units(resp, y, n):
    """resp: (images, units). Each unit takes the class with the largest mean response."""
    mean = np.stack([resp[y == c].mean(0) for c in range(10)])
    lab = mean.argmax(0)
    lab[mean.max(0) == 0] = -1
    return lab


def classify(resp, lab):
    score = np.full((len(resp), 10), -1.0)
    for c in range(10):
        if (lab == c).any():
            score[:, c] = resp[:, lab == c].mean(1)
    return score.argmax(1)


def run_stdp(a):
    (trx, tr_y), (vax, va_y), (tex, te_y) = data()
    rng = np.random.default_rng(a.seed)
    net = STDPNet(a.units, rng, eta=a.eta, theta_plus=a.theta_plus, theta0=a.theta0, x_tar=a.x_tar)
    enc = lambda img: rng.random((a.T, 784)) < img * a.pmax
    t0 = time.time()
    learn_ops = 0
    for ep in range(a.epochs):
        for i in rng.permutation(len(tr_y)):
            c, nin, nl = net.present(enc(trx[i]), True)
            learn_ops += nl + nin * a.units
        print("epoch", ep + 1, f"{time.time() - t0:.0f}s", flush=True)

    def respond(X):
        R = np.zeros((len(X), a.units))
        nin = 0
        for i, img in enumerate(X):
            c, k, _ = net.present(enc(img), False)
            R[i] = c
            nin += k
        return R, nin / len(X)

    Rtr, _ = respond(trx)
    lab = label_units(Rtr, tr_y, a.units)
    Rva, _ = respond(vax)
    Rte, nin = respond(tex)
    r = {"model": "stdp", "units": a.units, "T": a.T, "pmax": a.pmax, "eta": a.eta, "theta0": a.theta0,
         "theta_plus": a.theta_plus, "x_tar": a.x_tar, "epochs": a.epochs, "seed": a.seed,
         "val": float((classify(Rva, lab) == va_y).mean()), "acc": float((classify(Rte, lab) == te_y).mean()),
         "input_spikes": nin, "sops": nin * a.units, "updates": a.units * a.T,
         "output_spikes": float(Rte.sum(1).mean()), "dense_macs": 784 * a.units,
         "nonzero_macs": float((tex != 0).sum(1).mean() * a.units),
         "learn_ops_per_image": learn_ops / (a.epochs * len(tr_y)), "seconds": time.time() - t0}
    if a.save:
        np.savez(a.save, W=net.W, a=net.a, labels=lab)
    return r


def run_comp(a):
    (trx, tr_y), (vax, va_y), (tex, te_y) = data()
    rng = np.random.default_rng(a.seed)
    unit = lambda X: X / np.linalg.norm(X, axis=1, keepdims=True)
    U, V, S = unit(trx), unit(vax), unit(tex)
    W = U[rng.choice(len(U), a.units, replace=False)].copy()
    usage = np.full(a.units, 1.0 / a.units)
    t0 = time.time()
    steps, total = 0, a.epochs * len(tr_y)
    for ep in range(a.epochs):
        for i in rng.permutation(len(tr_y)):
            s = W @ U[i]
            j = int((s - a.conscience * (usage * a.units - 1)).argmax())
            lr = a.lr * (1 - steps / total) + 0.001
            W[j] += lr * (U[i] - W[j])
            W[j] /= np.linalg.norm(W[j])
            usage *= 0.999
            usage[j] += 0.001
            steps += 1

    def respond(X):
        s = X @ W.T
        R = np.zeros_like(s)
        j = s.argmax(1)
        R[np.arange(len(X)), j] = s[np.arange(len(X)), j]
        return R

    Rtr = respond(U)
    # a unit takes the majority class of the training images it wins
    lab = np.full(a.units, -1)
    win = Rtr.argmax(1)
    for j in range(a.units):
        if (win == j).any():
            lab[j] = np.bincount(tr_y[win == j], minlength=10).argmax()
    pred = lambda X: lab[(X @ W.T).argmax(1)]
    return {"model": "comp", "units": a.units, "lr": a.lr, "conscience": a.conscience, "epochs": a.epochs,
            "seed": a.seed, "val": float((pred(V) == va_y).mean()), "acc": float((pred(S) == te_y).mean()),
            "dense_macs": 784 * a.units, "nonzero_macs": float((tex != 0).sum(1).mean() * a.units),
            "learn_ops_per_image": float((trx != 0).sum(1).mean() * a.units + 2 * 784),
            "seconds": time.time() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=["stdp", "comp"])
    ap.add_argument("--units", type=int, default=100)
    ap.add_argument("--T", type=int, default=100)
    ap.add_argument("--pmax", type=float, default=0.2)
    ap.add_argument("--eta", type=float, default=0.05)
    ap.add_argument("--theta0", type=float, default=20.0)
    ap.add_argument("--theta-plus", type=float, default=0.5)
    ap.add_argument("--x-tar", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--conscience", type=float, default=0.0)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save")
    a = ap.parse_args()
    r = (run_stdp if a.model == "stdp" else run_comp)(a)
    json.dump(r, open(a.out, "w"), indent=1)
    print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
