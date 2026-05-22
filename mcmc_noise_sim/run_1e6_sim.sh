#!/bin/bash
# 运行1e6次PSO模式噪声模拟的示例脚本

# 配置参数
EVT_FILE="0901330101/ODF/PN_S003_Imaging_4spec_src.evt"
OUTPUT_FILE="fap_mc_1e6.npz"
NSIM=1000000
NWORKERS=64
CHUNK_SIZE=200
CHECKPOINT_INTERVAL=100

# PSO参数（快速版本，用于大规模模拟）
SWARM_SIZE=50
PSO_ITER=500

# 统计量配置
STATISTIC="h"
H_MMAX=3

# 能量范围
EMIN=500
EMAX=12000

# 运行模拟
python orbit_noise_sim_pso_checkpoint.py \
  --evt "$EVT_FILE" \
  --nsim $NSIM \
  --out "$OUTPUT_FILE" \
  --checkpoint-interval $CHECKPOINT_INTERVAL \
  --resume \
  --statistic $STATISTIC \
  --h-mmax $H_MMAX \
  --emin $EMIN \
  --emax $EMAX \
  --nworkers $NWORKERS \
  --chunk-size $CHUNK_SIZE \
  --swarm-size $SWARM_SIZE \
  --pso-iter $PSO_ITER \
  --seed 2025

echo "模拟完成！结果保存在: $OUTPUT_FILE"
