#!/usr/bin/env bash
set -euo pipefail
sleep "${1:-45}"
ssh -o ConnectTimeout=10 ubx1 'docker exec -i my_megamoe_node0 python3 -' \
  < /tmp/megamoe-r32-20261218/observe-suite.py \
  >> /tmp/megamoe-r32-20261218/suite-observations.jsonl \
  2>> /tmp/megamoe-r32-20261218/logs/suite-observer.stderr
tail -n 1 /tmp/megamoe-r32-20261218/suite-observations.jsonl
