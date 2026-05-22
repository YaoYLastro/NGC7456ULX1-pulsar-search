#!/bin/bash
# 运行1e6次PSO模式噪声模拟（优化配置）
# 优化策略：
# 1. 使用64个workers（充分利用多核）
# 2. chunk_size=200（平衡通信开销和并行度）
# 3. 降低PSO参数（swarm_size=30, pso_iter=300）以提升速度

python /home/yaoyl/WORK/my_paper/NGC7456ULX1/orbit_noise_sim_pso_checkpoint.py \
  --evt /home/yaoyl/WORK/my_paper/NGC7456ULX1/0901330101/ODF/PN_S003_Imaging_4spec_src.evt \
  --out /home/yaoyl/WORK/my_paper/NGC7456ULX1/fap_mc_1e6_pso_checkpoint_optimized.npz \
  --nsim 1000000 \
  --checkpoint-interval 100 \
  --resume \
  --keep-checkpoint-history \
  --statistic h \
  --h-mmax 3 \
  --emin 500 \
  --emax 12000 \
  --nworkers 64 \
  --chunk-size 200 \
  --swarm-size 30 \
  --pso-iter 300 \
  --seed 2025 2>&1 | tee fap_mc_1e6_optimized.log
