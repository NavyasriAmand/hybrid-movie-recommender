#!/usr/bin/env bash
# Runs the 3-level load test against a locally running API on :8080.
# Usage: bash benchmark/run.sh
set -euo pipefail

for USERS in 10 50 100; do
  echo "=== ${USERS} concurrent users ==="
  locust -f benchmark/locustfile.py --headless \
    -u "${USERS}" -r "${USERS}" -t 30s \
    --host http://localhost:8080 \
    --csv "benchmark/results/load_${USERS}u" \
    --only-summary
done
