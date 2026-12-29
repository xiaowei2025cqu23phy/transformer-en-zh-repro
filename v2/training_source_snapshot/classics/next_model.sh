#!/usr/bin/env bash
# Run the second model in the same manual session, on the same NPU, without concurrent training.
set -eo pipefail
cd "$(dirname "$0")"
test ! -d runs/CNN
test ! -f data/test.jsonl
if ! test -s runs/GRU/train.log; then
  trainer=$(cat checks/GRU.pid)
  tail --pid="$trainer" --sleep-interval=2 -n 0 -f checks/GRU.out >/dev/null
fi
test -s runs/GRU/train.log
test -s runs/GRU/timing.json
sha256sum -c checks/gru_start.sha256
sha256sum -c checks/cnn_start.sha256
date -Is
exec bash run.sh fit CNN
