"""Validation accuracy of the converted networks, so that the number of timesteps can be chosen
without looking at test images. Retrains the non-spiking network of each seed (same random numbers
as vision.py) and runs the converted network on the validation images.

Usage: python converted_val.py --out res_converted_val.json
"""
import argparse, json
import torch
import vision


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="0,1,2")
    a = ap.parse_args()
    tr, va, te = vision.load()
    out = []
    for seed in map(int, a.seeds.split(",")):
        ref = json.load(open(f"res_vision_{seed}.json"))["runs"]
        for kind in ("mlp", "cnn"):
            torch.manual_seed(seed)
            ann = vision.ANN(kind)
            vision.train(ann, tr, va, 20, seed, 1e-3)
            test = vision.accuracy(ann, te)
            expected = [r for r in ref if r["arch"] == kind and r["model"] == "ann"][0]["acc"]
            assert abs(test - expected) < 1e-6, (seed, kind, test, expected)
            for r in vision.run_converted(kind, vision.normalise(ann, tr), va, [4, 8, 16, 32, 64, 128]):
                out.append({"seed": seed, "arch": kind, "T": r["T"], "val": r["acc"]})
                print(out[-1], flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
