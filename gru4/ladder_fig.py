"""The comparison ladder for the GRU as one figure: spiking divided by each conventional version.

Usage: python ladder_fig.py --summary out/summary_gru.json --out out
Writes fig_gru_ladder.pdf (and .png). Uses LaTeX with the libertine fonts when they are installed.
"""
import shutil, subprocess
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNGS = ("float", "int8", "skip", "small", "delta")
LABELS = ["float", "8-bit", "8-bit,\nzeros\nskipped", "smaller\n8-bit", "delta"]


def have_tex():
    """Typeset figure text with LaTeX only if LaTeX and the libertine fonts are installed."""
    return bool(shutil.which("latex") and shutil.which("kpsewhich")
                and subprocess.run(["kpsewhich", "libertine.sty"], capture_output=True).returncode == 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default="out/summary_gru.json")
    ap.add_argument("--out", default="out")
    a = ap.parse_args()
    ladder = json.load(open(a.summary))["ladder"]
    plt.rcParams.update({"font.size": 7.5, "axes.linewidth": 0.5, "pdf.fonttype": 42, "text.usetex": have_tex(),
                         "text.latex.preamble": r"\usepackage{libertine}\usepackage[libertine]{newtxmath}"})
    fig, axs = plt.subplots(1, 4, figsize=(7.0, 2.5), sharey=True)
    metrics = (("ops", "Operations"), ("bytes_vec", "Weight bytes read"), ("time_vec", "Time, vector"),
               ("time_sc", "Time, scalar"))
    blue, grey = "#2a78d6", "#a8a8a8"
    for ax, (key, title) in zip(axs, metrics):
        ax.axhspan(0.04, 1, color="#eef4fc", lw=0, zorder=0)
        ax.axhline(1, color="#333333", lw=0.8, zorder=1)
        ax.axvline(2.5, color="#555555", lw=0.6, ls=(0, (3, 2)), zorder=1)
        for row in ladder:
            ys = []
            for r in RUNGS:
                v = [p[r][key] for p in row["per"] if p[r] is not None]
                ys.append(np.mean(v) if len(v) == len(row["per"]) else np.nan)
            main_ = (row["H"], row["T"]) == (256, 1)
            for seg in ((0, 3), (3, 5)):          # no line across the change of comparison
                ax.plot(range(*seg), ys[seg[0]:seg[1]], color=blue if main_ else grey,
                        lw=1.6 if main_ else 0.7, marker="o", ms=4.2 if main_ else 2.4,
                        mec="white", mew=0.5, zorder=3 if main_ else 2)
            if main_:
                for x, y in enumerate(ys):
                    below = x < 3          # at the same width the other lines lie above this one
                    ax.annotate(f"{y:.2f}", (x, y), xytext=(0, -6 if below else 6), textcoords="offset points",
                                ha="center", va="top" if below else "bottom", fontsize=6.6, color="#111111", zorder=4,
                                bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.85))
        ax.set_yscale("log")
        if key == "ops":          # which side of 1 is which, written once
            ax.text(1.0, 4.2, "spiking needs more", ha="center", va="center", fontsize=6.4, color="#444444")
            ax.text(1.0, 0.085, "spiking needs less", ha="center", va="center", fontsize=6.4, color="#1d5596")
        ax.set_ylim(0.05, 9)
        ax.set_yticks([0.1, 0.2, 0.5, 1, 2, 5], ["0.1", "0.2", "0.5", "1", "2", "5"])
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xticks(range(5), LABELS, fontsize=6.2)
        ax.set_xlim(-0.4, 4.4)
        ax.set_title(title, fontsize=7.8, pad=14)
        ax.text(1.0, 1.015, "same width", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=6.2)
        ax.text(3.5, 1.015, "equal quality", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=6.2)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axs[0].set_ylabel("spiking divided by conventional")
    H = [plt.Line2D([], [], color=blue, lw=1.6, marker="o", ms=4.2, mec="white", label="spiking, 256 units, one timestep"),
         plt.Line2D([], [], color=grey, lw=0.7, marker="o", ms=2.4, label="the four other spiking settings")]
    fig.legend(handles=H, ncol=2, frameon=False, loc="lower center", fontsize=6.8)
    fig.tight_layout(pad=0.3, w_pad=0.6, rect=(0, 0.07, 1, 1))
    os.makedirs(a.out, exist_ok=True)
    fig.savefig(os.path.join(a.out, "fig_gru_ladder.pdf"))
    fig.savefig(os.path.join(a.out, "fig_gru_ladder.png"), dpi=220)


if __name__ == "__main__":
    main()
