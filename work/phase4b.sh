#!/bin/zsh
cd ~/Documents/Learning/boston_map
PY=.venv-t/bin/python
echo "verify start $(date +%T)" > work/phase4b.log
for i in 0 1 2 3; do $PY model/batch.py work/vq$i.json --layers > work/vq$i.log 2>&1 & done
wait
echo "verify done $(date +%T)" >> work/phase4b.log
cat work/vq*.log | grep -v "^ \|Warning\|V\[DT\]" | cut -c1-200 >> work/phase4b.log
$PY model/optimise.py fit > /dev/null 2>&1
$PY model/optimise.py check >> work/phase4b.log 2>&1
for n in $($PY -c "import json; print(' '.join(json.load(open('work/verify_specs.json'))))"); do $PY model/export_web.py layers $n >> work/phase4b.log 2>&1; done
$PY model/export_web.py summary >> work/phase4b.log 2>&1
echo "all done $(date +%T)" >> work/phase4b.log
