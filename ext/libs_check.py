"""The trained direct-coded networks (MLP and CNN, T = 4, seed 0) run in other spiking libraries.

snntorch   : snnTorch Leaky neurons (beta 0.9, threshold 1, reset by subtraction, no reset delay)
spikingjelly: SpikingJelly LIFNode (tau 10 without input scaling, which is beta 0.9; soft reset)
neurobench : NeuroBench's SynapticOperations counter on the snnTorch version

The weights are the same; only the neuron and the counter come from the library. Reports accuracy on
the 1,000 test images, agreement of the predicted class with our code, hidden spikes per image and
spike-caused operations per image.

Usage: python libs_check.py --out res_libs.json
"""
import argparse, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import torch
import torch.nn as nn
import snntorch as snn
from spikingjelly.activation_based import neuron as sj_neuron, functional as sj_functional
from neurobench.benchmarks import Benchmark
from neurobench.models import SNNTorchModel
from neurobench.metrics.workload import SynapticOperations
from neurobench.metrics.static import ParameterCount
import vision

torch.set_num_threads(1)


class Net(nn.Module):
    """Same layers as vision.SNN; neurons supplied by a library. One call = one timestep; the first
    layer's input current is computed at the first step only and then held, as in vision.SNN."""

    def __init__(self, kind, sd, make):
        super().__init__()
        self.kind = kind
        self.L = vision.layers(kind)
        self.L.load_state_dict({k[2:]: v for k, v in sd.items() if k.startswith("L.")})
        self.N = nn.ModuleList([make() for _ in range(len(self.L) - 1)])
        self.make = make
        self.spikes = 0.0

    def reset(self):
        self.first = None
        self.mem = None

    def forward(self, x):
        if self.kind == "cnn" and x.dim() != 4:
            x = x.view(-1, 1, 28, 28)
        if self.first is None:
            self.first = vision.apply(self.L[0], x)
        z = self.first
        if self.mem is None:
            self.mem = [None] * len(self.N)
        for i, nrn in enumerate(self.N):
            if isinstance(nrn, snn.Leaky):
                if self.mem[i] is None:
                    self.mem[i] = torch.zeros_like(z)
                s, self.mem[i] = nrn(z, self.mem[i])
            else:
                s = nrn(z)
            self.spikes += s.sum().item()
            z = vision.apply(self.L[i + 1], s)
        return z


def run(net, x, T):
    net.reset()
    if hasattr(net.N[0], "v"):
        sj_functional.reset_net(net.N)
    out = 0
    for _ in range(T):
        out = out + net(x)
    return out / T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    _, _, te = vision.load()
    x, y, T = te[0], te[1], 4
    res = {}
    for kind in ("mlp", "cnn"):
        sd = torch.load(os.path.join(HERE, f"snn_{kind}_T{T}_seed0.pt"), weights_only=True)
        ours = vision.SNN(kind, T, "direct")
        ours.load_state_dict(sd)
        c = vision.count(ours, te)
        with torch.no_grad():
            ref = ours(x).argmax(1)
        r = {"ours": {"acc": (ref == y).float().mean().item(), "spikes": c["spikes"], "sops": c["sops"],
                      "analog_macs": c["analog_macs"]}}
        makers = {"snntorch": lambda: snn.Leaky(beta=0.9, threshold=1.0, reset_mechanism="subtract",
                                                reset_delay=False),
                  "spikingjelly": lambda: sj_neuron.LIFNode(tau=10.0, decay_input=False, v_threshold=1.0,
                                                            v_reset=None)}
        for name, make in makers.items():
            net = Net(kind, sd, make).eval()
            with torch.no_grad():
                pred = torch.cat([run(net, b, T).argmax(1) for b in x.split(500)])
                net_spikes = net.spikes
            r[name] = {"acc": (pred == y).float().mean().item(), "same_prediction": int((pred == ref).sum()),
                       "images": len(y), "spikes": net_spikes / len(y)}
        # NeuroBench: data of shape (batch, T, ...) with the image repeated; the wrapper calls the
        # network once per step, and NeuroBench hooks every weight layer
        class Wrapped(nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner

            def forward(self, data):
                self.inner.reset()
                if hasattr(self.inner.N[0], "v"):
                    sj_functional.reset_net(self.inner.N)
                return torch.stack([self.inner(data[:, t]) for t in range(data.shape[1])], 1)

        data = x.unsqueeze(1).repeat(1, T, 1) if kind == "mlp" else \
            x.view(-1, 1, 1, 28, 28).repeat(1, T, 1, 1, 1)
        loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(data, y), batch_size=1)
        for name, make in makers.items():
            model = SNNTorchModel(Wrapped(Net(kind, sd, make).eval()), custom_forward=True)
            bench = Benchmark(model, loader, [], [lambda out: out.sum(1).argmax(1)],
                              [[ParameterCount], [SynapticOperations]])
            nb = bench.run(quiet=True)
            r["neurobench_" + name] = {k: (v if not isinstance(v, torch.Tensor) else v.item())
                                       for k, v in nb.items()}
        res[kind] = r
        print(kind, json.dumps(r, default=float), flush=True)
    json.dump(res, open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
