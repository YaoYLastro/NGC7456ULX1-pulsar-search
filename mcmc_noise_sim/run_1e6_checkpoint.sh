#!/bin/bash
# 运行1e6次PSO模式噪声模拟（带checkpoint功能）

python /home/yaoyl/WORK/my_paper/NGC7456ULX1/orbit_noise_sim_pso_checkpoint.py \
  --evt /home/yaoyl/WORK/my_paper/NGC7456ULX1/0901330101/ODF/PN_S003_Imaging_4spec_src.evt \
  --out /home/yaoyl/WORK/my_paper/NGC7456ULX1/fap_mc_1e6_pso_checkpoint.npz \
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
  --chunk-size 200 \
  --swarm-size 50 \
  --pso-iter 500 \
  --seed 2025
