#!/usr/bin/env bash
set -euo pipefail

# Wide-orbit phase-PSO search for the 2023 candidate.
# The full 0.22--0.23 Hz candidate band is split into two broad sub-bands,
# and the orbital space is split into overlapping regions so that each PSO run
# still has a tractable search volume.

cd "$(dirname "$0")"

mkdir -p pso_phase_wide_orbit_2023

declare -a REGIONS=(
  "R1_a1_01_40_P035_150 1 40 35 150"
  "R2_a1_30_70_P060_180 30 70 60 180"
  "R3_a1_60_100_P080_180 60 100 80 180"
  "R4_a1_85_140_P100_260 85 140 100 260"
  "R5_a1_01_90_P180_500 1 90 180 500"
)

declare -a FREQS=(
  "f220_225 0.2225 0.0025"
  "f225_230 0.2275 0.0025"
)

declare -a SEEDS=("2026050411" "2026050412")

for region in "${REGIONS[@]}"; do
  read -r rlabel a1min a1max pbmin pbmax <<< "${region}"
  for freq in "${FREQS[@]}"; do
    read -r flabel fcenter fspan <<< "${freq}"
    for seed in "${SEEDS[@]}"; do
      out="pso_phase_wide_orbit_2023/${rlabel}_${flabel}_seed${seed}.npz"
      log="pso_phase_wide_orbit_2023/${rlabel}_${flabel}_seed${seed}.log"
      echo "[$(date -Is)] START ${rlabel} ${flabel} seed=${seed}" | tee -a pso_phase_wide_orbit_2023/wide_master.log
      python3 run_pintore_style_pso_phase_checkpoint.py \
        --epoch 2023 \
        --emin 500 \
        --emax 12000 \
        --maxharm 5 \
        --a1-min "${a1min}" \
        --a1-max "${a1max}" \
        --pb-min-ks "${pbmin}" \
        --pb-max-ks "${pbmax}" \
        --freq-center "${fcenter}" \
        --freq-span "${fspan}" \
        --fdot-center 1.0e-8 \
        --fdot-span 1.0e-8 \
        --swarm 240 \
        --n-iter 8000 \
        --record-every 200 \
        --checkpoint-every 200 \
        --seed "${seed}" \
        --out "${out}" > "${log}" 2>&1
      echo "[$(date -Is)] DONE ${rlabel} ${flabel} seed=${seed}" | tee -a pso_phase_wide_orbit_2023/wide_master.log
    done
  done
done

echo "[$(date -Is)] ALL DONE" | tee -a pso_phase_wide_orbit_2023/wide_master.log
