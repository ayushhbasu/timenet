#!/bin/bash
python run.py --unlab 12000 --epochs 12 --seeds 3 --budgets 5 20 100 --out results_main.json > log_main.txt 2>&1
for t in 0 1 2; do
  python run.py --unlab 12000 --epochs 12 --seeds 2 --budgets 20 --active $t --out results_abl_$t.json > log_abl_$t.txt 2>&1
done
echo ALLDONE > done.flag
