#!/bin/bash
# 平衡版本：在速度和精度之间平衡
python orbit_noise_sim.py \
  --evt 0901330101/ODF/PN_S003_Imaging_4spec_src.evt \
  --emin 30.0 --emax 12000.0 \
  --nsim 50000 \
  --statistic h --h-mmax 20 \
  --swarm-size 50 --pso-iter 1000 \
  --out fap_mc_2023_H_test_50000_balanced.npz \
  --nworkers 32 --chunk-size 50 \
  --evt-fit gev --evt-bootstrap 1000
