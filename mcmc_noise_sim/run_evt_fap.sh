#!/bin/bash
# 使用EVT/GEV方法快速计算FAP（推荐方法）
# 只需要5,000次模拟，耗时~1-2小时（vs 8-21天）

python /home/yaoyl/WORK/my_paper/NGC7456ULX1/orbit_noise_sim_pso_checkpoint.py \
  --evt /home/yaoyl/WORK/my_paper/NGC7456ULX1/0901330101/ODF/PN_S003_Imaging_4spec_src.evt \
  --out /home/yaoyl/WORK/my_paper/NGC7456ULX1/fap_mc_5k_gev.npz \
  --nsim 5000 \
  --checkpoint-interval 50 \
  --resume \
  --keep-checkpoint-history \
  --evt-fit gev \
  --evt-bootstrap 1000 \
  --statistic h \
  --h-mmax 3 \
  --emin 500 \
  --emax 12000 \
  --nworkers 64 \
  --chunk-size 50 \
  --swarm-size 30 \
  --pso-iter 300 \
  --seed 2025 2>&1 | tee fap_mc_5k_gev.log

echo ""
echo "完成后，运行分析："
echo "python analyze_fap_mc.py --npz fap_mc_5k_gev.npz --gev --gev-bootstrap 1000 --paper-style --outdir plots_gev"
