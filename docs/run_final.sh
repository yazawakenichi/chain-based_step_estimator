#!/bin/bash
# 評価の確定: seed 0-4、途中のエポックも保存して入れ子の中でエポックも選べるようにする
cd "$(dirname "$0")/.."
DS=~/raspicat2/rosbags/chain/tsudanuma/tooi/dataset_circuit_v2
for s in 0 1 2 3 4; do
  python3 compare.py "$DS" --common '--task contact_onset' \
    --config 'hx711=' --config 'both=--extra cmd_vel --extra odom' \
    --eval-epochs 25,50,100,150,200 --inner-folds 4 --frozen-extra --seed $s \
    --out runs/report/final_seed$s > runs/report/final_seed$s.log 2>&1
done
