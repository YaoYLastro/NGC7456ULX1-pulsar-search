#!/usr/bin/env bash
set -euo pipefail

# Pintore-style ensemble PSO: split 0.226--0.227 Hz into four sub-bands and
# run multiple random seeds in a local region around the 2023 candidate.

cd "$(dirname "$0")"

mkdir -p pso_phase_ensemble_2023

declare -a CENTERS=("0.226125" "0.226375" "0.226625" "0.226875")
declare -a LABELS=("f226000_226250" "f226250_226500" "f226500_226750" "f226750_227000")
declare -a SEEDS=("2026050401" "2026050402" "2026050403")

for idx in "${!CENTERS[@]}"; do
  center="${CENTERS[$idx]}"
  label="${LABELS[$idx]}"
  for seed in "${SEEDS[@]}"; do
    out="pso_phase_ensemble_2023/${label}_seed${seed}.npz"
    log="pso_phase_ensemble_2023/${label}_seed${seed}.log"
    echo "[$(date -Is)] START ${label} seed=${seed} center=${center}" | tee -a pso_phase_ensemble_2023/ensemble_master.log
    python3 run_pintore_style_pso_phase_checkpoint.py \
      --epoch 2023 \
      --emin 500 \
      --emax 12000 \
      --maxharm 5 \
      --a1-min 82 \
      --a1-max 86 \
      --pb-min-ks 119.5 \
      --pb-max-ks 122.5 \
      --freq-center "${center}" \
      --freq-span 0.000125 \
      --fdot-center 1.526515982633913e-9 \
      --fdot-span 3e-10 \
      --swarm 160 \
      --n-iter 5000 \
      --record-every 100 \
      --checkpoint-every 100 \
      --seed "${seed}" \
      --out "${out}" > "${log}" 2>&1
    echo "[$(date -Is)] DONE ${label} seed=${seed}" | tee -a pso_phase_ensemble_2023/ensemble_master.log
  done
done

echo "[$(date -Is)] ALL DONE" | tee -a pso_phase_ensemble_2023/ensemble_master.log
