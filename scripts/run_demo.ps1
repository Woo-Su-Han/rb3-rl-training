# Gazebo 데모 실행 — 학습된 모델로 롤아웃 후 mp4 저장
#
# 사용법:
#   1. 먼저 Gazebo 실행: docker compose up gazebo
#   2. Gazebo 준비 후 (약 100초) 이 스크립트 실행:
#      .\scripts\run_demo.ps1
#      또는: .\scripts\run_demo.ps1 -Model "runs/sac_P2_seed2060683171_20260317_080452/best_model/best_model.zip"
#
# 출력: runs/demo_rollout.mp4

param(
    [string]$Model = "runs/sac_P1_seed2136463248_20260318_050752/best_model/best_model.zip",
    [int]$NEpisodes = 3,
    [string]$Output = "runs/demo_rollout.mp4"
)

$ProjectDir = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $ProjectDir

Write-Host "[INFO] 모델: $Model"
Write-Host "[INFO] 에피소드: $NEpisodes"
Write-Host "[INFO] 출력: $Output"
Write-Host "[INFO] Gazebo가 실행 중이어야 합니다. (docker compose up gazebo)"
Write-Host ""

$cmd = @"
cd /ros2_ws &&
pip3 install 'numpy<2' matplotlib -q 2>/dev/null || true &&
python3 src/rbpodo_rl/rbpodo_rl/test_env.py \
  --model $Model \
  --save $Output \
  --n-episodes $NEpisodes \
  --no-show
"@

docker compose run --rm gazebo bash -c $cmd

Write-Host ""
Write-Host "[INFO] 완료. 결과: $Output"
