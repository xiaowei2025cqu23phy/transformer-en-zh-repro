#!/usr/bin/env bash
cd "$(dirname "$0")" || exit 1
source "$HOME/Ascend/cann-9.0.0/set_env.sh" || exit 1
set -eo pipefail
export PYTHONPATH="$PWD/../.deps:$PYTHONPATH"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
test ! -e data/test.jsonl
mkdir -p checks packs
sha256sum -c input.sha256
while IFS= read -r job; do
    test ! -e data/test.jsonl
    tag="${job//\//_}"
    if test -s "packs/$tag.sha256"; then sha256sum -c "packs/$tag.sha256"; continue; fi
    if ! test -s "runs/$job/timing.json"; then
        echo "BEGIN $job $(date -Is)"
        python -u trainer.py "$job" </dev/null 2>&1 | tee "checks/$tag.log"
    fi
    test -s "runs/$job/timing.json"
    cp "checks/$tag.log" "runs/$job/train.log"
    find "runs/$job" -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > "checks/$tag.sha256"
    tar czf "packs/$tag.tar.gz" "runs/$job" "checks/$tag.sha256" "checks/$tag.log"
    sha256sum "packs/$tag.tar.gz" > "packs/$tag.sha256"
    echo "DONE $job $(date -Is)"
done < jobs.txt
test ! -e data/test.jsonl
sha256sum -c input.sha256
cat packs/*.sha256 > checks/completed.sha256
echo "DEV_ONLY_FINISHED $(date -Is)"
