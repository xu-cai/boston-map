#!/bin/zsh
cd ~/Documents/Learning/boston_map
PY=.venv-t/bin/python
while pgrep -f rerun_all.sh >/dev/null; do sleep 30; done
echo "runs done $(date +%T)" > work/phase4.log
$PY model/optimise.py fit >> work/phase4.log 2>&1
$PY model/optimise.py search >> work/phase4.log 2>&1
# verification runs with map layers, up to 3 at a time
$PY - <<'P'
import json
v = json.load(open("work/verify_specs.json")); it = list(v.items())
for i in range(3): json.dump(dict(it[i::3]), open(f"work/vq{i}.json", "w"))
P
for i in 0 1 2; do $PY model/batch.py work/vq$i.json --layers > work/vq$i.log 2>&1 & done
wait
echo "verify done $(date +%T)" >> work/phase4.log
cat work/vq*.log >> work/phase4.log
$PY model/optimise.py check >> work/phase4.log 2>&1
for n in $($PY -c "import json; print(' '.join(json.load(open('work/verify_specs.json'))))"); do $PY model/export_web.py layers $n >> work/phase4.log 2>&1; done
$PY model/export_web.py layers ref >> work/phase4.log 2>&1
$PY model/export_web.py summary >> work/phase4.log 2>&1
echo "all done $(date +%T)" >> work/phase4.log
