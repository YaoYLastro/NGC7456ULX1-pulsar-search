#!/bin/bash
# 快速测试串行版本（1000次模拟）
# 用于验证串行版本是否正常工作
# 预计耗时：~9小时

python /home/yaoyl/WORK/my_paper/NGC7456ULX1/orbit_noise_sim_pso_checkpoint.py \
  --evt /home/yaoyl/WORK/my_paper/NGC7456ULX1/0901330101/ODF/PN_S003_Imaging_4spec_src.evt \
  --out /home/yaoyl/WORK/my_paper/NGC7456ULX1/fap_mc_1k_serial_test.npz \
  --nsim 1000 \
  --checkpoint-interval 20 \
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
  --seed 2025 2>&1 | tee fap_mc_1k_serial_test.log

echo ""
echo "=========================================="
echo "测试完成！"
echo "=========================================="
echo ""
echo "如果测试成功，可以运行完整版本："
echo "./run_50k_serial.sh"
echo ""
