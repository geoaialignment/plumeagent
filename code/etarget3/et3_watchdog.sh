#!/bin/zsh
# Watchdog for the local out-of-sample backbone run (research/etarget3/20261107/PREDICTION.md).
# Runs et3_local_run.py with one worker. If no new episode is completed for STALL_MIN minutes, it stops the runner, sets the
# unfinished episode journal aside (run/failed/, never deleted), restarts the Homebrew Ollama service (PI approval 2026-11-07),
# waits until Ollama answers, and resumes. Ends when all 76 episodes exist or after MAX_RESTARTS restarts.
ROOT=/Users/jangwonpark/Library/CloudStorage/Dropbox/todo/toolbox/Developing/MAPL-EMIT
D=$ROOT/research/etarget3/20261107
C=$D/run/ollama/C
LOG=$D/watchdog.log
STALL_MIN=${STALL_MIN:-30}
MAX_RESTARTS=${MAX_RESTARTS:-8}
cd $ROOT
count() { ls $C 2>/dev/null | grep -c '__r0.json$' }
log() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" >> $LOG }
wait_ollama() {
  for i in $(seq 1 40); do
    if curl -s -m 60 localhost:11434/v1/chat/completions -H 'Content-Type: application/json' \
       -d '{"model":"qwen3.5:9b","messages":[{"role":"user","content":"Reply with OK."}],"max_tokens":20}' | grep -q choices; then
      log "ollama responsive (try $i)"; return 0; fi
    sleep 30
  done
  log "ollama not responsive after 40 tries"; return 1
}
restart_ollama() {
  log "restarting ollama service"
  brew services restart ollama >> $LOG 2>&1
  sleep 10
  wait_ollama
}
setaside() {
  mkdir -p $D/run/failed
  for f in $C/*.part*(N); do mv "$f" "$D/run/failed/stalled_$(date +%s)_${f:t}"; log "set aside ${f:t}"; done
}
restarts=0
while true; do
  n=$(count)
  if [[ $n -ge 76 ]]; then log "all 76 episodes present"; break; fi
  setaside
  log "starting runner at $n/76"
  PYTHONPATH=src $ROOT/envs/mapl/bin/python experiments/etarget3/et3_local_run.py --workers 1 >> $D/run.log 2>&1 &
  pid=$!
  last=$n; t_last=$(date +%s)
  while kill -0 $pid 2>/dev/null; do
    sleep 60
    n=$(count)
    if [[ $n -gt $last ]]; then last=$n; t_last=$(date +%s); fi
    if (( $(date +%s) - t_last > STALL_MIN * 60 )); then
      log "stall: no new episode for $STALL_MIN min at $n/76; stopping runner $pid"
      kill $pid; sleep 5; kill -9 $pid 2>/dev/null
      break
    fi
  done
  n=$(count)
  if [[ $n -ge 76 ]]; then log "all 76 episodes present"; break; fi
  restarts=$((restarts + 1))
  if [[ $restarts -gt $MAX_RESTARTS ]]; then log "stopping after $MAX_RESTARTS restarts at $n/76"; break; fi
  restart_ollama || { log "giving up: ollama does not answer"; break; }
done
log "watchdog end at $(count)/76"
