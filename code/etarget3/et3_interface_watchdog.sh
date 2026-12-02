#!/bin/zsh
# Runs the free (local qwen) parts of the tool-interface test in sequence under a stall watchdog (as et3_watchdog.sh): if no episode is
# completed for STALL_MIN minutes, stop the runner, set the unfinished journal aside (never deleted), restart the Homebrew Ollama service
# (PI approval 2026-11-07), wait until it answers, and resume.
ROOT=/Users/jangwonpark/Library/CloudStorage/Dropbox/todo/toolbox/Developing/MAPL-EMIT
D=$ROOT/research/etarget3/20261108_interface
LOG=$D/watchdog.log
STALL_MIN=${STALL_MIN:-30}; MAX_RESTARTS=${MAX_RESTARTS:-8}
cd $ROOT
log() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" >> $LOG }
wait_ollama() {
  for i in $(seq 1 40); do
    if curl -s -m 60 localhost:11434/v1/chat/completions -H 'Content-Type: application/json' \
       -d '{"model":"qwen3.5:9b","messages":[{"role":"user","content":"Reply with OK."}],"max_tokens":20}' | grep -q choices; then
      log "ollama responsive (try $i)"; return 0; fi
    sleep 30
  done
  log "ollama not responsive"; return 1
}
for spec in "closed R,R3,T 114" "current R3 38"; do
  set -- ${=spec}; cfg=$1; laws=$2; need=$3
  C=$D/run/$cfg/ollama
  count() { ls $C 2>/dev/null | grep -c '__r0.json$' }
  restarts=0
  while true; do
    n=$(count); [[ $n -ge $need ]] && { log "$cfg: $n/$need done"; break; }
    mkdir -p $D/run/failed; for f in $C/*.part*(N); do mv "$f" "$D/run/failed/stalled_$(date +%s)_${cfg}_${f:t}"; log "set aside ${f:t}"; done
    log "$cfg: starting runner at $n/$need"
    PYTHONPATH=src $ROOT/envs/mapl/bin/python experiments/etarget3/et3_interface_run.py --config $cfg --backbone ollama --laws $laws >> $D/run_${cfg}_ollama.log 2>&1 &
    pid=$!; last=$n; t_last=$(date +%s)
    while kill -0 $pid 2>/dev/null; do
      sleep 60; n=$(count)
      if [[ $n -gt $last ]]; then last=$n; t_last=$(date +%s); fi
      if (( $(date +%s) - t_last > STALL_MIN * 60 )); then log "$cfg: stall at $n/$need; stopping $pid"; kill $pid; sleep 5; kill -9 $pid 2>/dev/null; break; fi
    done
    n=$(count); [[ $n -ge $need ]] && { log "$cfg: $n/$need done"; break; }
    restarts=$((restarts + 1)); [[ $restarts -gt $MAX_RESTARTS ]] && { log "$cfg: giving up after $MAX_RESTARTS restarts at $n/$need"; break; }
    log "restarting ollama"; brew services restart ollama >> $LOG 2>&1; sleep 10; wait_ollama || { log "giving up"; break; }
  done
done
log "watchdog end"
