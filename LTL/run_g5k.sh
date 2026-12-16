#!/bin/bash
# OAR batch job generating the LTL benchmark on Grid'5000 and writing its manifest.
# Usage: oarsub -S ./LTL/run_g5k.sh   (from the repository root; `test` as argument: 14 tasks only)
#OAR -n ltl-bench
#OAR -q default
#OAR -p paradoxe
#OAR -l host=4,walltime=0:50
#OAR -O LTL/logs/gen_%jobid%.out
#OAR -E LTL/logs/gen_%jobid%.err
set -uo pipefail
cd "$OAR_WORKDIR"
PY=${PY:-$HOME/envs/spot/bin/python}
echo "job $OAR_JOB_ID started $(date) on: $(uniq "$OAR_NODEFILE" | tr '\n' ' ')"
$PY LTL/generate.py list > LTL/logs/tasks.txt
if [ "${1:-}" = test ]; then
  for f in DwyerPatterns RecurrencePatterns RandomConjunctsFromBasis RandomRecurrenceCombinations OrderedSequence RecurrentOrderedSequence Hamming; do
    grep "^$f/" LTL/logs/tasks.txt | grep L64_N100 | head -2
  done > LTL/logs/tasks_test.txt
  mv LTL/logs/tasks_test.txt LTL/logs/tasks.txt
fi
echo "$(wc -l < LTL/logs/tasks.txt) tasks"
# One task per instance, 15 minutes at most each; existing instances are skipped.
parallel --ssh oarsh --sshloginfile "$OAR_NODEFILE" --workdir . -j 48 \
  --joblog "LTL/logs/genlog_$OAR_JOB_ID.tsv" \
  "[ -s LTL/instances/{}.json ] || timeout 900 $PY LTL/generate.py one {} 2> LTL/logs/err/{= s:/:__:g =}.txt" \
  :::: LTL/logs/tasks.txt || true
echo "$(find LTL/instances -name '*.json' | wc -l) instances, $(date)"
$PY LTL/verify.py --manifest LTL/instances LTL/manifest.csv
echo "verified: $(awk -F, 'NR>1 && $(NF-1)==1' LTL/manifest.csv | wc -l) / $(($(wc -l < LTL/manifest.csv) - 1)), $(date)"
