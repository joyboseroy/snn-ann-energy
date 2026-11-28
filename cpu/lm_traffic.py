"""Bytes read per generated token for a conventional and a binary spiking language model of the
same shape. Pure arithmetic from the stated shapes; nothing is trained or measured.

conventional: all weights (8 bits each) once per batch of B tokens, plus the cached keys and
              values (8 bits per number).
spiking     : over T timesteps, only the weight columns of units that fire (share f per step), not
              shared between the tokens of a batch, plus a cache holding T one-bit values per number.
             "ratio_waste" assumes that fetching those weights moves twice as many bytes as needed.
"""
import json
MODELS = {"1 billion weights": dict(P=1.0e9, layers=22, width=256),
          "8 billion weights": dict(P=8.0e9, layers=32, width=1024)}
CONTEXT = 8192
out = []
for name, m in MODELS.items():
    cache = 2 * m["layers"] * CONTEXT * m["width"]                # bytes at 8 bits
    for T, f, B in ((1, 0.1, 1), (1, 0.25, 1), (2, 0.25, 1), (4, 0.25, 1), (4, 0.1, 1), (8, 0.25, 1),
                    (1, 0.25, 8), (1, 0.1, 8)):
        dense = m["P"] / B + cache
        spk = T * f * m["P"] + cache * T / 8
        out.append(dict(model=name, T=T, f=f, B=B, cache_MB=cache / 1e6, dense_GB=dense / 1e9,
                        spiking_GB=spk / 1e9, ratio=spk / dense, ratio_waste=(spk + T * f * m["P"]) / dense))
        print(name, T, f, B, "cache %.0f MB  dense %.2f GB  spiking %.2f GB  ratio %.2f"
              % (cache / 1e6, dense / 1e9, spk / 1e9, spk / dense))
for x in out:
    print(x["model"], x["T"], x["f"], x["B"], "%.2f %.2f" % (x["ratio"], x["ratio_waste"]))
json.dump(out, open("res_lm_traffic.json", "w"), indent=1)
