#!/usr/bin/env bash
cd "$(dirname "$0")" || exit 1
source "$HOME/Ascend/cann-9.0.0/set_env.sh" || exit 1
set -eo pipefail
export PYTHONPATH="$PWD/../.deps:$PYTHONPATH"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 PYTHONUTF8=1
test ! -e data/test.jsonl
mkdir -p checks
sha256sum -c input.sha256
for variant in 等宽单头 不缩放点积 可学习位置; do
    if test -s "runs/$variant/timing.json"; then continue; fi
    export NMT_APPENDIX="$variant"
    python -u nmt_experiment.py train --name "$variant" 2>&1 | tee "checks/$variant.log"
    cp "checks/$variant.log" "runs/$variant/train.log"
done
find runs -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > remote.sha256
tar czf dev_only.tar.gz runs checks remote.sha256 plan.json
sha256sum dev_only.tar.gz
