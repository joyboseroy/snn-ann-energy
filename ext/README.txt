Further experiments: other spiking units and learning rules, few-bit activations, a count for
computing in memory, learning-rate checks and comparisons with other simulators.

Run after the commands in ../README.md and ../cpu/README.txt. They write ../res_vision_<seed>.json,
../out/summary.json, ../ann_mlp_seed0.pt, ../cpu/res_row_rnn_<seed>.json and ../cpu/models.pkl,
which the programs here read. For the character-level check put input.txt (Tiny Shakespeare) in ../gru4/.

Training runs. Each line of a jobs file is a run name followed by its arguments, and queue.sh writes
runs/<name>.json (finished runs are skipped). The files with "tune" in the run names are the searches
on validation data. Create the folders first, then use 2 workers or as many as there are cores.

  mkdir -p runs logs
  ./queue.sh neurons.py     jobs_tune.txt 2
  ./queue.sh neurons.py     jobs_row.txt  2
  ./queue.sh neurons.py     jobs_img.txt  2
  ./queue.sh conv_row_lr.py jobs_conv.txt 2
  ./queue.sh conv_row_lr.py jobs_convH.txt 2
  ./queue.sh conv_row_lr.py jobs_convn.txt 2
  ./queue.sh conv_row_lr.py jobs_convn3.txt 2
  ./queue.sh conv_leaky.py  jobs_leaky.txt 2
  ./queue.sh conv_leaky.py  jobs_leaky3.txt 2
  for i in 1 2 3 4 5 6 F; do ./queue.sh stdp.py jobs_stdp$i.txt 2; done
  ./queue.sh lowbit.py      jobs_low.txt 2
  ./queue.sh retune_img.py  jobs_retune.txt 2
  ./queue.sh text_units.py  jobs_text.txt 2

Timings (nothing else should be using the processor):

  cd cpu && sh build.sh
  for r in 0 1 2; do for l in vec sc; do
    python time_row.py --lib $l --rep $r --out res_row_learn_${l}_$r.json
    python time_img.py --lib $l --rep $r --out res_img_lr_${l}_$r.json
  done; done
  python summarise_row.py
  python summarise_img.py
  cd ..

Summaries and checks against other tools (needs brian2, snntorch, spikingjelly, neurobench,
nengo and nengo-loihi):

  python lowbit_table.py
  python crossbar.py
  python train_lif.py
  python brian_ext.py lif --weights snn_mlp_T4_seed0.pt --T 4 --out res_brian_lif.json
  python brian_ext.py izh --weights runs/img_mlp_izh_T8_s0.pt --T 8 --out res_brian_izh.json
  python brian_ext.py stdp --out res_brian_stdp.json
  python libs_check.py --out res_libs.json
  python nengo_check.py --weights ../ann_mlp_seed0.pt --images 1000 --out res_nengo.json

The saved result files (runs/*.json, res_*.json, cpu/res_*.json) are included, so the tables of the
paper can be rebuilt without training. First rebuild ../out/summary.json as described in
../README.md, then:

  python make_ext_tables.py --out out
