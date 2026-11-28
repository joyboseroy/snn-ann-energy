The recurrent network (GRU) computed in four ways: dense (float and 8-bit), 8-bit with zeros
skipped, delta, and hybrid spiking.

Needs Python 3.13, torch 2.15, numpy 2.5, matplotlib, gcc 13, and for the timings a processor
with AVX-512 VNNI. Put the Tiny Shakespeare file input.txt (Karpathy, char-rnn) in this folder.
This folder uses ../cpu/kern.c and ../cpu/bench.py. Run all commands in this folder.

Build the two timing libraries:
  gcc -O3 -march=native -ffp-contract=off -fPIC -shared gru_kern.c -o libgru_vec.so -lmvec -lm
  gcc -O2 -funroll-loops -fno-tree-vectorize -fno-tree-slp-vectorize -ffp-contract=off -DSCALAR \
      -fPIC -shared gru_kern.c -o libgru_sc.so -lm

Train the 75 networks (about two and a half hours on two cores):
  python runjobs.py main.txt 2

Check the C routines against PyTorch, then time them on an idle machine:
  for l in vec sc; do python gru_bench.py check --lib $l --runs runs --out check_$l.json; done
  for r in 0 1 2; do for l in vec sc; do
    python gru_bench.py time --lib $l --runs runs --rep $r --out t_${l}_$r.json; done; done

Tables, figure and summary:
  python analyse_gru.py --runs runs --times . --out out

The results used in the paper are included: runs/*.json, t_*.json, check_*.json and
summary_gru.json. Weights are included for the dense networks, which is enough for the
analysis step, and for the spiking (256 units, one timestep) and delta networks of the main
comparison in Figure 2, which is enough for measure_energy.py. The check and timing steps
need all weights, so train first.

Measuring energy (no result in the paper comes from this step). On a Linux machine with an
Intel or AMD processor and readable RAPL counters (not a virtual machine), build the scalar
library above, put input.txt here and run
  sudo python measure_energy.py --lib sc --out energy_sc.json
(and --lib vec on a processor with AVX-512 VNNI). It prints time, package energy and energy
above idle, spiking divided by each conventional version, with the quality of each. It takes
about five minutes per library at the default settings.

Learning rates and the surrogate width were chosen on validation text with one seed and 1,200
steps (tune*.txt, tuning_results/): dense lr 0.016 at 128 units, also used for delta; spiking
lr 0.008 and k=2 at 256 units and one timestep.
