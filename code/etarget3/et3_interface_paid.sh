#!/bin/zsh
# Paid part of the tool-interface test (research/etarget3/20261108_interface/PREDICTION.md): Haiku and luna, neutral R/R3/T, then current
# R3. Sequential processes share one cost ledger (run/ledger.json; cap USD 2 across all of them). Restartable: finished episodes are skipped.
cd "${0:A:h}/../.." || exit 1
D=research/etarget3/20261108_interface
export PAID_LLM_APPROVED=1
for bb in haiku luna; do
  for spec in "neutral R,R3,T" "current R3"; do
    cfg=${spec%% *}; laws=${spec##* }
    echo "$(date '+%F %T') $cfg/$bb start" >> $D/paid.log
    envs/mapl/bin/python experiments/etarget3/et3_interface_run.py --config $cfg --backbone $bb --laws $laws --workers 2 >> $D/run_${cfg}_${bb}.log 2>&1
    echo "$(date '+%F %T') $cfg/$bb exit $?" >> $D/paid.log
  done
done
echo "$(date '+%F %T') paid part end" >> $D/paid.log
