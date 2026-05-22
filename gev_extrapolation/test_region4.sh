#!/bin/bash
# Test Region 4 first (local region containing our best solution)
# Region 4: a1 ∈ [80, 90], Porb ∈ [1.2, 1.6] days (adjusted to center on our best solution at ~1.395 days)

cd "$(dirname "$0")"

mkdir -p leahy_regions

# Run Region 4 with higher resolution for testing
python3 run_leahy_region.py \
  --region 4 \
  --a1-min 80 \
  --a1-max 90 \
  --pb-min-days 1.2 \
  --pb-max-days 1.6 \
  --n-a1 80 \
  --n-pb 80 \
  --workers 32

echo "Region 4 test completed!"
