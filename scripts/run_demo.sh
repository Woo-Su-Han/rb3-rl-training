#!/bin/bash
# Gazebo 데모 실행 — 학습된 모델로 롤아웃
#
# 사용법:
#   1. 먼저 Gazebo 실행: docker compose up gazebo
#   2. Gazebo 준비 후 (약 100초) 이 스크립트 실행:
#
#   # Gazebo에서만 확인 (영상 저장 없음)
#   ./scripts/run_demo.sh --gazebo-only
#   ./scripts/run_demo.sh --gazebo-only runs/sac_P1_seed2053771879_20260317_060941/best_model/best_model.zip  # 3/17 P1 300k
#   ./scripts/run_demo.sh --gazebo-only runs/sac_P_seed1716117109_20260313_082206/best_model/best_model.zip   # 3/13 Gazebo 300k (고정목표→같은동작)
#   ./scripts/run_demo.sh --gazebo-only --random-goal runs/sac_P_seed1716117109_20260313_082206/...           # 3/13 + 랜덤목표로 다양한 동작
#
#   # mp4 저장
#   ./scripts/run_demo.sh runs/sac_P1_seed2053771879_20260317_060941/best_model/best_model.zip 3 runs/demo.mp4

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR"

GAZEBO_ONLY=false
RANDOM_GOAL=false
ARGS=()
for a in "$@"; do
  if [ "$a" = "--gazebo-only" ]; then GAZEBO_ONLY=true
  elif [ "$a" = "--random-goal" ]; then RANDOM_GOAL=true
  else ARGS+=("$a"); fi
done

MODEL="${ARGS[0]:-runs/sac_P1_seed2053771879_20260317_060941/best_model/best_model.zip}"
N_EPISODES="${ARGS[1]:-3}"
OUTPUT="${ARGS[2]:-runs/demo_rollout.mp4}"

echo "[INFO] 모델: $MODEL"
echo "[INFO] 에피소드: $N_EPISODES"
if $GAZEBO_ONLY; then
  echo "[INFO] 모드: Gazebo만 확인 (저장 없음)"
fi
if $RANDOM_GOAL; then
  echo "[INFO] 랜덤 목표+시작 (다양한 동작)"
fi
if ! $GAZEBO_ONLY; then
  echo "[INFO] 출력: $OUTPUT"
fi
echo "[INFO] Gazebo가 실행 중이어야 합니다."
echo "[INFO]   터미널1: docker compose up gazebo  (먼저 실행, 100초 대기)"
echo "[INFO]   터미널2: 이 스크립트 실행"
echo ""

# Gazebo 컨테이너가 떠 있으면 exec로 같은 컨테이너에서 실행 (joint_states 확실)
if docker compose ps gazebo 2>/dev/null | grep -q "Up"; then
  USE_EXEC=true
  echo "[INFO] Gazebo 실행 중 → 같은 컨테이너에서 데모 실행"
else
  USE_EXEC=false
  echo "[WARN] Gazebo가 실행 중이지 않을 수 있습니다. joint_states 대기에서 멈출 수 있음."
fi
echo ""

RANDOM_GOAL_ARG=""
if $RANDOM_GOAL; then RANDOM_GOAL_ARG="--random-goal"; fi

DEMO_CMD="source /opt/ros/humble/setup.bash &&
  source /ros2_ws/install/setup.bash 2>/dev/null || true &&
  export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp &&
  cd /ros2_ws &&
  pip3 install 'numpy<2' matplotlib -q 2>/dev/null || true &&
  python3 src/rbpodo_rl/rbpodo_rl/test_env.py \
    --model $MODEL \
    --gazebo-only \
    --n-episodes $N_EPISODES \
    $RANDOM_GOAL_ARG"

if ! $GAZEBO_ONLY; then
  DEMO_CMD="source /opt/ros/humble/setup.bash &&
    source /ros2_ws/install/setup.bash 2>/dev/null || true &&
    export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp &&
    cd /ros2_ws &&
    pip3 install 'numpy<2' matplotlib -q 2>/dev/null || true &&
    python3 src/rbpodo_rl/rbpodo_rl/test_env.py \
      --model $MODEL \
      --save $OUTPUT \
      --n-episodes $N_EPISODES \
      --no-show \
      $RANDOM_GOAL_ARG"
fi

if $USE_EXEC; then
  docker compose exec gazebo bash -c "$DEMO_CMD"
else
  docker compose run --rm gazebo bash -c "$DEMO_CMD"
fi

if ! $GAZEBO_ONLY; then
  echo ""
  echo "[INFO] 완료. 결과: $OUTPUT"
fi
