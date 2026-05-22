#!/bin/bash
# 运行50,000次PSO模式噪声模拟（带checkpoint和GEV拟合）
# 用于回复审稿人意见：增加模拟次数以提高稳健性
# 预计耗时：~9-10小时（使用优化配置）

python /home/yaoyl/WORK/my_paper/NGC7456ULX1/orbit_noise_sim_pso_checkpoint.py \
  --evt /home/yaoyl/WORK/my_paper/NGC7456ULX1/0901330101/ODF/PN_S003_Imaging_4spec_src.evt \
  --out /home/yaoyl/WORK/my_paper/NGC7456ULX1/fap_mc_50k_checkpoint.npz \
  --nsim 50000 \
  --checkpoint-interval 100 \
  --resume \
  --keep-checkpoint-history \
  --evt-fit gev \
  --evt-bootstrap 1000 \
  --evt-alpha 0.05 \
  --statistic h \
  --h-mmax 3 \
  --emin 500 \
  --emax 12000 \
  --nworkers 64 \
  --chunk-size 50 \
  --swarm-size 30 \
  --pso-iter 300 \
  --seed 2025 2>&1 | tee fap_mc_50k_checkpoint.log

echo ""
echo "=========================================="
echo "运行完成！"
echo "=========================================="
echo ""
echo "下一步：分析结果"
echo "python analyze_fap_mc.py \\"
echo "  --npz fap_mc_50k_checkpoint.npz \\"
echo "  --gev --gev-bootstrap 1000 \\"
echo "  --paper-style --outdir plots_50k_gev"
echo ""
