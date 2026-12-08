#!/bin/zsh
# Runs the single-point ablations without touching the code in Attempt2/.
# Phase 1: the three trainings (+ 14-day main.py comparison) run in parallel.
# Phase 2: the 40-world evaluations run one after another (each uses all CPU cores).
cd "${0:A:h}"
ABLATIONS=(A1_bed_types_only A2_realistic_stays_only A4_urgent_hospital_only)

for a in $ABLATIONS; do
  (cd "$a" && rm -f nesy_policy.pt && python -u main.py > run_log.txt 2>&1) &
done
wait

for a in $ABLATIONS; do
  (cd "$a" && python -u evaluate.py > eval_log.txt 2>&1)
done

python -u summarize.py | tee ablation_summary.txt
