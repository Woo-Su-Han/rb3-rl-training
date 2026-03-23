#!/bin/bash
# WSL에서 P3 학습 실행
#
# 사용법:
#   bash scripts/run_p3.sh
#   P2_RUN_PATH=runs/sac_P1_xxx P3_CKPT=runs/sac_P1_xxx/final_model.zip bash scripts/run_p3.sh
#
# 사전: Gazebo 실행 필요
#   docker compose up gazebo -d

cd "$(dirname "$0")/.."
P2_RUN_PATH="${P2_RUN_PATH:-runs/sac_P1_seed63971013_20260319_015744}"
P3_CKPT="${P3_CKPT:-$P2_RUN_PATH/final_model.zip}"

echo "P2_RUN_PATH=$P2_RUN_PATH"
echo "P3_CKPT=$P3_CKPT"
echo ""

P2_RUN_PATH="$P2_RUN_PATH" P3_CKPT="$P3_CKPT" docker compose run --rm train-p3
