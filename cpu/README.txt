Processor timings (Section 6 of the paper). Run after the commands in ../README.md, which write
../res_vision_<seed>.json and ../out/summary.json that bench.py reads.

Needs gcc (13.3 was used), scipy, and for the vector build a processor with AVX-512 VNNI.
Run in this folder.

  sh build.sh
  for k in rnn lstm; do for s in 0 1 2; do
    python rowrnn.py --kind $k --seed $s --out res_row_${k}_$s.json
  done; done
  for k in rnn lstm; do for s in 0 1 2; do
    python rowrnn.py --kind $k --seed $s --steps 2 --out res_row_${k}_k2_$s.json   (two steps per row; did not help)
  done; done
  python small_ann.py rnn
  python small_ann.py lstm
  python bench.py prepare
  python bench.py small
  for r in 0 1 2; do for l in vec sc; do
    python bench.py run --lib $l --rep $r --out res_cpu_${l}_$r.json
  done; done
  python analyse_cpu.py --results . --out out
  python lm_traffic.py                                       (Section 8, arithmetic only)
  cd .. && python core.py --results . --out out --cpu cpu/out/summary_cpu.json

Nothing else should be using the processor while bench.py runs. Times will differ between
machines. To rebuild the tables and figure from the saved timings:
  python analyse_cpu.py --results results --out out

tune_*.py are the validation-only searches behind the settings of the spiking recurrent networks;
their logs are in results/. They record the search as it was run and use earlier default settings.

python perop.py --results results --out tab_perop.tex   writes the time-per-operation table.
python lm_traffic.py                                    writes the memory-traffic calculation.
