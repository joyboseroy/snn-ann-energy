How often a spiking network and a conventional one give the same answer (table "Matched quality,
different answers").

Needs the saved networks written by the earlier steps:
  ../{lstm,slstm,rnn,rsnn,tf,stf1,stf2,stf4}_seed{0,1}.pt   lang.py
  ../cpu/row_{rnn,lstm}_{ann,snn}_seed{0,1,2}.pt            cpu/rowrnn.py
  ../gru4/runs/{ann_H256,ann_H96,snn_H256_T1}_s{0,1,2}.pt   gru4/gru4.py
and ../out/summary.json from core.py (chosen numbers of timesteps). The image networks are
retrained inside the script, and every network is checked against its recorded test result.

Run from the code folder:
  python agree/agree.py --data input.txt --out agree/res_agree.json
  python agree/table.py agree/res_agree.json agree/tab_agree.tex
