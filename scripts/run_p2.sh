#!/bin/bash
# WSL에서 P2 학습 실행
#
# 사용법:
#   bash scripts/run_p2.sh
#   P1_RUN_PATH=runs/sac_P1_xxx bash scripts/run_p2.sh
#   P2_CKPT=runs/xxx/final_model.zip bash scripts/run_p2.sh
#
# 사전: Gazebo 실행 필요
#   docker compose up gazebo -d

cd "$(dirname "$0")/.."
P1_RUN_PATH="${P1_RUN_PATH:-runs/sac_P1_seed63971013_20260319_015744}"
P2_CKPT="${P2_CKPT:-$P1_RUN_PATH/final_model.zip}"

echo "P1_RUN_PATH=$P1_RUN_PATH"
echo "P2_CKPT=$P2_CKPT"
echo ""

P1_RUN_PATH="$P1_RUN_PATH" P2_CKPT="$P2_CKPT" docker compose run --rm train-p2
