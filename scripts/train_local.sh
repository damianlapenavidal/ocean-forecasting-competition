#!/bin/bash
set -euo pipefail
CONFIG=${1:-configs/baseline.yaml}
python -m src.train --config "$CONFIG"