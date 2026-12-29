#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 -B get_base.py
bash run.sh
python3 -B check_bundle.py | tee checks/check_bundle.log
python3 -B archive/rebuild.py --refit | tee checks/rebuild.log
