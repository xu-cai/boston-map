#!/bin/zsh
cd ~/Documents/Learning/boston_map
.venv-t/bin/python model/run_scenario.py ref '{}' --layers 2>&1 | grep "^ref:" > work/ref_rerun.log
for i in 0 1 2; do .venv-t/bin/python model/batch.py work/queue$i.json > work/queue$i.log 2>&1 & done
wait
