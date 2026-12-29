#!/usr/bin/env bash
# Only stage explicit commands. No scheduler and no implicit test run.
cd "$(dirname "$0")" || exit 1
source "$HOME/Ascend/cann-9.0.0/set_env.sh" || exit 1
set -eo pipefail
export PYTHONPATH="$PWD/.deps:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PYTHONUTF8=1
mkdir -p checks runs
case "$1" in
  install)
    python -m pip install --disable-pip-version-check --target .deps --no-index --no-deps wheels/*.whl | tee checks/install.log
    sha256sum wheels/*.whl > checks/wheels.sha256
    npu-smi info > checks/npu-smi.txt
    python -c "import sacrebleu;print(sacrebleu.__version__)"
    ;;
  bench)
    test ! -e data/test.jsonl
    python -u nmt_experiment.py bench 2>&1 | tee checks/bench.log
    ;;
  train)
    test ! -e data/test.jsonl
    test ! -e locked.json
    for name in 完整 去位置编码; do
        if test -s "runs/$name/timing.json"; then
            echo "Already fitted $name"
            continue
        fi
        test ! -d "runs/$name"
        python -u nmt_experiment.py train --name "$name" 2>&1 | tee "checks/$name.log"
        cp "checks/$name.log" "runs/$name/train.log"
    done
    ;;
  lock)
    test ! -e data/test.jsonl
    python -u final_eval.py lock 2>&1 | tee checks/lock.log
    ;;
  test)
    test -s data/test.jsonl
    test -s locked.json
    test ! -e checks/test_started.json
    python -u final_eval.py test --lock-sha256 "$2" 2>&1 | tee checks/test.log
    ;;
  backup|bundle)
    test -s locked.json
    if [ "$1" = bundle ]; then test -s checks/test_done.json; package=result.tar.gz; else package=backup.tar.gz; fi
    mkdir -p checks/remote_source
    cp network.py corpus.py nmt_experiment.py scoring.py final_eval.py remote.sh checks/remote_source/
    find runs checks -type f ! -name 'remote.sha256' ! -name '*.pid' ! -name 'nohup*' -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > remote.sha256
    sha256sum locked.json data/*.json* >> remote.sha256
    tar czf "$package" runs checks remote.sha256 locked.json
    sha256sum "$package"
    ;;
  *) echo 'Choose install, bench, train, lock, backup, test <lock_sha256> or bundle' >&2; exit 2;;
esac
