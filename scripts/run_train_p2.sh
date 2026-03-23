#!/bin/bash
set -e
. /opt/ros/humble/setup.bash
. /ros2_ws/install/setup.bash 2>/dev/null || true
export PYTHONPATH=/ros2_ws/src/rbpodo_rl
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp

echo '[INFO] Gazebo 준비 대기 중 (90초)...'
sleep 90
cd /ros2_ws
pip3 install 'numpy<2' -q 2>/dev/null || true

CKPT="${P2_CKPT:-$P1_RUN_PATH/best_model/best_model.zip}"
echo "[INFO] P2 체크포인트: $CKPT"

python3 src/rbpodo_rl/rbpodo_rl/train.py \
  --resume \
  --stage P2 \
  --run-path "$P1_RUN_PATH" \
  --ckpt "$CKPT" \
  --total-steps 100000 \
  --save-freq 20000 \
  --eval-final-only \
  --eval-no-ros
