#!/usr/bin/env bash
set -euo pipefail

# Run a wide-orbit, narrow-frequency PSO ensemble to map out the banana degeneracy.
# We use the phase-parameterized PSO. By keeping the frequency tightly constrained
# around the known solution but opening up the orbital parameters, the PSO particles
# will naturally trace out the degenerate "banana" ridge.

cd "$(dirname "$0")"

mkdir -p pso_wide_banana

declare -a SEEDS=("101" "102" "103" "104" "105" "106" "107" "108")

for seed in "${SEEDS[@]}"; do
  out="pso_wide_banana/wide_banana_seed${seed}.npz"
  log="pso_wide_banana/wide_banana_seed${seed}.log"
  
  # Run in background
  python3 run_pintore_style_pso_phase_checkpoint.py \
    --epoch 2023 \
    --emin 500 \
    --emax 12000 \
    --maxharm 5 \
    --a1-min 40 \
    --a1-max 130 \
    --pb-min-ks 70 \
    --pb-max-ks 180 \
    --freq-center 0.226585 \
    --freq-span 0.00015 \
    --fdot-center 1.5e-9 \
    --fdot-span 1.0e-9 \
    --swarm 150 \
    --n-iter 2000 \
    --record-every 10 \
    --checkpoint-every 2000 \
    --seed "${seed}" \
    --out "${out}" > "${log}" 2>&1 &
done

echo "Waiting for 8 PSO runs to finish..."
wait
echo "All done!"
