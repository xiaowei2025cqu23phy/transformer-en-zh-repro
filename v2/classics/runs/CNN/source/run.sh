#!/usr/bin/env bash
cd "$(dirname "$0")" || exit 1
source "$HOME/Ascend/cann-9.0.0/set_env.sh" || exit 1
set -eo pipefail
export PYTHONPATH="$PWD/../.deps:$PYTHONPATH"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
mkdir -p checks runs
sha256sum -c plan.sha256
case "$1" in
  fit)
    name="$2"
    [[ "$name" == GRU || "$name" == CNN ]] || exit 1
    test ! -d "runs/$name"
    test ! -f locked.json
    test ! -f data/test.jsonl
    python -u engine.py bench "$name" 2>&1 | tee "checks/$name-bench.log"
    python -u engine.py train "$name" 2>&1 | tee "checks/$name-train.log"
    cp "checks/$name-train.log" "runs/$name/train.log"
    echo "$name complete"
    ;;
  lock)
    test ! -f data/test.jsonl
    test ! -e locked.json
    python -u evaluate.py lock 2>&1 | tee checks/lock.log
    ;;
  test)
    test ! -e checks/test_started.json
    test -s data/test.jsonl
    python -u evaluate.py test "$2" 2>&1 | tee checks/test.log
    ;;
  *) exit 1;;
esac
