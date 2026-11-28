# Rebuild the paper's figures and tables from the saved results. No training is needed.
PY   ?= python3
DATA ?= gru4/input.txt

.PHONY: figure2 tables gru all check breakeven clean

figure2:    ## the comparison ladder (Figure 2), from gru4/summary_gru.json
	$(PY) gru4/ladder_fig.py --summary gru4/summary_gru.json --out out

tables:     ## image, row, timing, agreement and further-experiment tables, and two figures
	$(PY) core.py --results results --out out --cpu cpu/results/summary_cpu.json
	$(PY) cpu/analyse_cpu.py --results cpu/results --out out
	$(PY) cpu/perop.py --results cpu/results --out out/tab_perop.tex
	$(PY) agree/table.py agree/res_agree.json out/tab_agree.tex
	cd ext && $(PY) make_ext_tables.py --out ../out

gru:        ## recompute the GRU summary, tables and figures from the runs (needs the text file)
	@test -f $(DATA) || { echo "Put the Tiny Shakespeare file at $(DATA) first (see README.md)."; exit 1; }
	$(PY) gru4/analyse_gru.py --runs gru4/runs --times gru4 --data $(DATA) --out out
	$(PY) gru4/ladder_fig.py --summary out/summary_gru.json --out out

all: tables gru check

check:      ## compare rebuilt tables with the ones printed in the paper
	$(PY) tools/check_tables.py out reference

breakeven:  ## example of the break-even condition (directly coded MLP, Loihi figures)
	$(PY) tools/break_even.py --r 0.124 --u 0.0026 --d 0.145 --es 23.6 --eu 81 --em 1.0

clean:
	rm -rf out
