# snn-ann-energy

Code and saved results for the paper

> Joy Bose. *When Does Spiking Computation Save Energy? A Comparison Ladder from MLPs to Transformers.*

The question: does spiking computation use less energy than a functionally matched conventional
implementation, and does the answer change with the architecture?

A spiking network is compared with a conventional network that is given its own savings one at a time
(8-bit numbers, skipping zeros, smaller or pruned layers, passing on only changes), at stated quality.
The event-driven side uses less energy only if `w * rho < 1`, where `w` compares the number of
operations and `rho` the energy of each.

| Kind of evidence | What |
|---|---|
| Measured here | quality on test data; run time on one processor core |
| Counted here | operations, spikes, weight bytes read |
| Calculated here | bytes read per token by language models |
| Modelled here | chip energy: our counts times published energy per operation |
| Reported by others | energy and power of chips and whole systems |

No energy or power was measured in this work.

## Rebuild the paper's results (no training)

Note: Before running make, extract gru4/runs.zip into gru4/, and ext/runs/convn_H96_s0.zip into ext/runs/.

    pip install -r requirements.txt
    make figure2     # the comparison ladder, from saved results
    make tables      # most other tables and two more figures
    make gru         # GRU tables and figure; needs the text file, see below
    make check       # compare the rebuilt tables with the paper's

Results are written to `out/`. `make all` runs `tables`, `gru` and `check`. For `make gru`, put the
Tiny Shakespeare file `input.txt` (Karpathy, char-rnn repository) at `gru4/input.txt`. Figures are
typeset with LaTeX and the libertine fonts if installed, and with matplotlib's own text otherwise.

| In the paper | Command | File in `out/` |
|---|---|---|
| Figure 2 | `make figure2` or `make gru` | `fig_gru_ladder.pdf` |
| Figures 3, 4 | `make tables` | `fig_phase.pdf`, `fig_cpu.pdf` |
| Figure 5 | `make gru` | `fig_gru.pdf` |
| Tables 6, 20 | `make gru` | `tab_gru_ladder.tex`, `tab_gru_all.tex` |
| Tables 7, 18, 19 | `make tables` | `tab_cpu.tex`, `tab_cpu_base.tex`, `tab_perop.tex` |
| Tables 8, 9, 13, 14, 17, 21, 22, 23, 24 | `make tables` | `tab_x_*.tex` |
| Tables 15, 16, 27, 28 | `make tables` | `tab_activity.tex`, `tab_agree.tex`, `tab_breakeven.tex`, `tab_lean.tex` |

Figure 1 is drawn in the paper's LaTeX source. The other tables are written in that source; all
tables of the paper are also in `results_csv/`.

## What an energy claim needs

These are the requirements the paper sets for saying that a spiking network saves energy
(Appendix H).

| Step | |
|---|---|
| A. Fix the job | 1. Same task, data and boundary of measurement. 2. Quality of both sides, with a stated margin. 3. Same architecture where possible. |
| B. Give the conventional side its savings | 4. Fewer bits. 5. Skipping zeros. 6. Smaller or pruned model. 7. Passing on only changes. |
| C. Count what each side does | 8. Timesteps and spike-triggered operations. 9. Neuron updates and remaining dense arithmetic. 10. Memory traffic. |
| D. Cost it | 11. Energy per operation on both machines. 12. Idle power, communication, input and output. 13. Measured energy per input at equal quality. |

Stages A to C support a statement about operations and memory traffic. Run times on a stated machine
add a statement about speed there. Published energies per operation give a modelled energy. Only step 13
supports the statement that one network saved energy. The paper does not reach step 13, and applies
only some of the steps in stage B to most architectures.

To take step 13 for the recurrent text model on one general-purpose processor, `gru4/measure_energy.py`
reads the processor's energy counters while it runs the networks of Figure 2 (Linux, not a virtual
machine; see `gru4/README.txt`). No result in the paper comes from it. It was checked here only with a
simulated counter, and it would not settle the question for neuromorphic chips.

## The break-even condition

    python tools/break_even.py --r 0.124 --u 0.0026 --d 0.145 --es 23.6 --eu 81 --em 1.0

## What is here

| Path | Contents |
|---|---|
| `vision.py`, `lang.py`, `core.py`, `lean.py`, `quant8.py` | matched image and text pairs, counting, pruning, 8-bit check |
| `cpu/` | processor timings and the memory-traffic calculation |
| `gru4/` | the recurrent text network computed in four ways, and the ladder figure |
| `agree/` | agreement of spiking and conventional answers |
| `ext/` | other neurons and learning rules, few-bit activations, memory-array count, simulator checks |
| `tools/break_even.py` | the break-even condition |
| `results/`, `cpu/results/`, `ext/runs/` | saved outputs of the runs |
| `reference/` | the generated tables as printed in the paper, used by `make check` |
| `results_csv/` | the tables of the paper as CSV files, and the published chip figures used |

Software versions are in `requirements.txt` (Python 3.13). The runs used a 2-core CPU.
Timings differ between machines.

## Training and timing from scratch

```text
cpu/ holds the processor timings of the image and row-by-row pairs and the memory-traffic
calculation (lm_traffic.py); see cpu/README.txt.
gru4/ holds the study of the recurrent network in four versions; see gru4/README.txt.
agree/ compares the answers of spiking and conventional networks input by input; see agree/README.txt.

The matplotlib figures use LaTeX with the libertine fonts when these are installed.
Text data: the Tiny Shakespeare file input.txt from Karpathy's char-rnn repository.
Run all commands in this folder. The runs used a 2-core CPU, one thread per process.

  for s in 0 1 2; do python vision.py --seed $s --out res_vision_$s.json; done
  python converted_val.py --out res_converted_val.json
  for s in 0 1; do
    python lang.py --seed $s --data input.txt --out res_lang_$s.json --only lstm,slstm,rnn,rsnn,tf
    python lang.py --seed $s --data input.txt --out res_stf_$s.json --only stf1,stf2,stf4
  done
  python brian_check.py --weights ann_mlp_seed0.pt --T 32 --images 100 --out res_brian.json
  python core.py --results . --out out
  python tune_stf.py --data input.txt --variant widedecay      (validation-only tuning run)
  python quant8.py --part images --out res_quant_images.json
  python quant8.py --part text --data input.txt --out res_quant_text.json
  python recount_text.py --data input.txt --out res_recount_text.json
  for s in 0 1 2; do python lean.py --seed $s --out res_lean_$s.json; done
  python core.py --results . --out out          (again: it now needs the res_lean files too)

On a first run, core.py skips the pruning table because lean.py has not run yet. quant8.py and
lean.py read out/summary.json from that first run; the second run of core.py adds the table.

quant8.py (the 8-bit quality check) reads out/summary.json from core.py and the res_*.json files.
The text part also needs the *_seed*.pt model files that lang.py writes.

vision.py also writes ann_mlp_seed0.pt, which brian_check.py reads; a copy is included.
To rebuild tables and figures from the saved runs:
  python core.py --results results --out out --cpu cpu/results/summary_cpu.json

results/ holds the output of every run used in the paper. res_lang_0.json also contains one
"stf1" entry from the first spiking Transformer design (no distance weighting, narrow gradient,
3.48 bits per character). core.py ignores it and takes the spiking Transformer from res_stf_*.json.
The recurrent and non-spiking text runs were made before the two Transformer settings were added
to lang.py; those settings do not change the recurrent or non-spiking models.

The published chip figures are listed at the top of core.py; their sources are in the paper.

ext/ holds the further experiments; see ext/README.txt (run it after the steps above).
```
