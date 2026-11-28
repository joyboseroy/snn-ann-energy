"""Retrain (deterministically) the direct-coded leaky integrate-and-fire networks of the main study
with T = 4, seed 0, check the recorded accuracy and save the weights for the simulator checks."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import torch, vision

torch.set_num_threads(1)
tr, va, te = vision.load()
ref = json.load(open(os.path.join(HERE, "../res_vision_0.json")))["runs"]
for kind in ("mlp", "cnn"):
    torch.manual_seed(0)
    m = vision.SNN(kind, 4, "direct")
    vision.train(m, tr, va, 20, 0, 1e-3)
    acc = vision.accuracy(m, te)
    want = [r for r in ref if r["arch"] == kind and r.get("coding") == "direct" and r["T"] == 4][0]
    print(kind, "accuracy", acc, "recorded", want["acc"], "sops", vision.count(m, te)["sops"], want["sops"])
    torch.save(m.state_dict(), os.path.join(HERE, f"snn_{kind}_T4_seed0.pt"))
