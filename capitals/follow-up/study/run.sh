#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
mkdir -p checks models inputs results
run() { local step="$1"; shift; python3 -B "$step.py" "$@" | tee "checks/$step.log"; }
run generate
run labels
run audit_rewards
run linear
run match
run freeze
python3 -B generate.py --new-test | tee checks/splits.log
run make_test
run predict
run evaluate
run contrasts
run bridge
run diagnose
run verify_choices
run test_contrasts
run recheck
run report
