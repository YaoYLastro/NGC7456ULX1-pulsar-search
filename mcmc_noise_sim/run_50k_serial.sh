#!/bin/bash
# 运行50,000次PSO模式噪声模拟（串行版本，用于调试）
# 串行版本避免并行问题，虽然慢但更稳定
# 预计耗时：~450小时（~19天），但可以看到实时进度

python /home/yaoyl/WORK/my_paper/NGC7456ULX1/orbit_noise_sim_pso_checkpoint.py \
  --evt /home/yaoyl/WORK/my_paper/NGC7456ULX1/0901330101/ODF/PN_S003_Imaging_4spec_src.evt \
  --out /home/yaoyl/WORK/my_paper/NGC7456ULX1/fap_mc_50k_serial.npz \
  --nsim 50000 \
  --checkpoint-interval 50 \
  --resume \
  --keep-checkpoint-history \
  --evt-fit gev \
  --evt-bootstrap 1000 \
  --evt-alpha 0.05 \
  --statistic h \
  --h-mmax 3 \
  --emin 500 \
  --emax 12000 \
  --nworkers 1 \
  --chunk-size 50 \
  --swarm-size 30 \
  --pso-iter 300 \
  --seed 2025 2>&1 | tee fap_mc_50k_serial.log

echo ""
echo "=========================================="
echo "运行完成！"
echo "=========================================="
echo ""
echo "下一步：分析结果"
echo "python analyze_fap_mc.py \\"
echo "  --npz fap_mc_50k_serial.npz \\"
echo "  --gev --gev-bootstrap 1000 \\"
echo "  --paper-style --outdir plots_50k_gev"
echo ""
