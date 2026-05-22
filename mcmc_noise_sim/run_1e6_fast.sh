#!/bin/bash
# 运行1e6次PSO模式噪声模拟（快速配置）
# 优化策略：
# 1. 使用64个workers
# 2. chunk_size=50（较小，进度更新更频繁，负载更均衡）
# 3. 降低PSO参数（swarm_size=30, pso_iter=300）以大幅提升速度
# 4. 启用debug模式以便监控进度

python /home/yaoyl/WORK/my_paper/NGC7456ULX1/orbit_noise_sim_pso_checkpoint.py \
  --evt /home/yaoyl/WORK/my_paper/NGC7456ULX1/0901330101/ODF/PN_S003_Imaging_4spec_src.evt \
  --out /home/yaoyl/WORK/my_paper/NGC7456ULX1/fap_mc_1e6_pso_checkpoint_fast.npz \
  --nsim 1000000 \
  --checkpoint-interval 100 \
  --resume \
  --keep-checkpoint-history \
  --debug \
  --statistic h \
  --h-mmax 3 \
  --emin 500 \
  --emax 12000 \
  --nworkers 64 \
  --chunk-size 50 \
  --swarm-size 30 \
  --pso-iter 300 \
  --seed 2025 2>&1 | tee fap_mc_1e6_fast.log
