"""
test.py — 학습된 모델 평가 스크립트

사용법:
  # Gazebo 실행 중일 때
  python test.py --ckpt runs/sac_RT1_seed42_xxx/final_model.zip --stage RT1

  # 에피소드 수 변경
  python test.py --ckpt <path> --stage RT1 --episodes 50

  # Gazebo 없이 FK 시뮬레이션만 (빠른 체크)
  python test.py --ckpt <path> --stage RT1 --no-ros
"""

from __future__ import annotations

import os
import sys
import argparse
import threading
import time
from datetime import datetime

import numpy as np
import rclpy
from stable_baselines3 import SAC, PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor, VecNormalize
from stable_baselines3.common.utils import set_random_seed

from rbpodo_rl.envs.ros2_interface import ROS2Interface
from rbpodo_rl.envs.single_robot_env import RobotReachEnv


# ── 스테이지별 환경 파라미터 (train.py와 동일) ────────────────────────────

_REWARD_BASE = dict(
    progress_weight=40.0,
    success_bonus=50.0,
    self_collision_penalty=8.0,
    self_safe_margin=0.03,
    self_safety_weight=0.1,
    ext_collision_penalty=8.0,
    ext_safety_weight=0.1,
    singularity_weight=0.5,
    singularity_mu_soft=0.028,
    time_penalty_weight=0.0,
    action_l2_weight=0.0,
    action_smooth_weight=0.0,
)

_STAGE_KWARGS = {
    "RT1": dict(
        **_REWARD_BASE,
        goal_table="table2",
        y_delta_start=0.12,
        y_delta_end=0.25,
        z_min_start=0.28,
        z_min_end=0.13,
        curriculum_episodes=3_000,
        sr_advance_thresh=0.65,
        max_steps=500,
        tol_pos=0.05,
        topk=5,
        adaptive_dq_scale=True,
        adaptive_dq_dist_ref=0.20,
        adaptive_dq_min_scale=0.40,
        adaptive_dq_max_scale=3.0,
        randomize_start=False,
    ),
    "RT2": dict(
        **_REWARD_BASE,
        goal_table="table2",
        y_delta_start=0.18,
        y_delta_end=0.25,
        z_min_start=0.13,
        z_min_end=0.13,
        curriculum_episodes=2_000,
        sr_advance_thresh=0.70,
        max_steps=500,
        tol_pos=0.05,
        topk=5,
        adaptive_dq_scale=True,
        adaptive_dq_dist_ref=0.20,
        adaptive_dq_min_scale=0.30,
        adaptive_dq_max_scale=2.50,
        randomize_start=True,
        q0_safe_threshold=0.03,
    ),
    "RT3": dict(
        **_REWARD_BASE,
        goal_workspace={
            "x": (-0.25, 0.55),
            "y": (-0.65,  0.65),
            "z": ( 0.13,  0.75),
        },
        curriculum_episodes=1_000,
        sr_advance_thresh=0.70,
        max_steps=500,
        tol_pos=0.05,
        topk=5,
        adaptive_dq_scale=True,
        adaptive_dq_dist_ref=0.20,
        adaptive_dq_min_scale=0.30,
        adaptive_dq_max_scale=2.50,
        randomize_start=True,
        q0_safe_threshold=0.03,
        q0_ext_clearance=0.05,
        skip_start_collision=True,
    ),
}


def make_env(ros, stage: str, seed: int):
    def _init():
        return RobotReachEnv(ros=ros, seed=seed, **_STAGE_KWARGS[stage])
    return _init


def run_eval(model, env, n_episodes: int, deterministic: bool = True,
             skip_start_collision: bool = False):
    """n_episodes 에피소드 실행 후 결과 반환.

    skip_start_collision=True 이면 랜덤 시작 위치 자체가 충돌인 에피소드
    (1~2 스텝 만에 ext_collision 종료)를 카운트에서 제외하고 재시도한다.
    """
    rewards, lengths, successes = [], [], []
    ep = 0
    skipped = 0
    max_tries = n_episodes * 5  # 무한루프 방지 상한

    while ep < n_episodes and (ep + skipped) < max_tries:
        obs = env.reset()
        done = False
        ep_reward = 0.0
        ep_length = 0
        ep_success = False
        info: dict = {}

        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, done_arr, infos = env.step(action)
            done = done_arr[0]
            ep_reward += float(reward[0])
            ep_length += 1
            info = infos[0] if infos else {}
            if info.get("success_pose", False):
                ep_success = True

        # 랜덤 시작 위치 충돌 에피소드 제외 (세팅 중 충돌이지 정책 실패가 아님)
        if skip_start_collision and ep_length <= 2 and info.get("ext_collision"):
            skipped += 1
            print(f"  [skip] 시작 위치 충돌 에피소드 제외 (누적 {skipped}건)")
            continue

        ep += 1
        rewards.append(ep_reward)
        lengths.append(ep_length)
        successes.append(float(ep_success))

        status = "✓" if ep_success else "✗"
        reason = ""
        if not ep_success and ep_length <= 5:
            if info.get("ws_collision"):
                reason = " [ws_coll]"
            elif info.get("ext_collision"):
                reason = " [ext_coll]"
            elif info.get("self_collision"):
                reason = " [self_coll]"
            elif info.get("tcp_floor_coll") or info.get("tcp_floor_collision"):
                reason = " [tcp_floor]"
        print(f"  [{ep:3d}/{n_episodes}] {status}  reward={ep_reward:7.2f}  "
              f"steps={ep_length:4d}  success_rate={np.mean(successes):.3f}{reason}")

    if skipped:
        print(f"  [INFO] 시작 위치 충돌 제외 에피소드: {skipped}건")
    return np.array(rewards), np.array(lengths), np.array(successes)


def main():
    parser = argparse.ArgumentParser(description="학습된 모델 평가")
    parser.add_argument("--ckpt",       type=str, required=True,
                        help="모델 .zip 경로  (예: runs/sac_RT1_.../final_model.zip)")
    parser.add_argument("--stage",      type=str, default="RT1",
                        choices=["RT1", "RT2", "RT3"])
    parser.add_argument("--episodes",   type=int, default=100,
                        help="평가 에피소드 수 (기본 100)")
    parser.add_argument("--seed",       type=int, default=0)
    parser.add_argument("--no-ros",     action="store_true",
                        help="Gazebo 없이 FK 시뮬레이션으로 평가")
    parser.add_argument("--normalize",  action="store_true",
                        help="VecNormalize 사용 시 (학습 때 --normalize 썼으면 필요)")
    parser.add_argument("--vecnorm-path", type=str, default=None,
                        help="vecnormalize.pkl 경로 (--normalize 시 필요)")
    parser.add_argument("--stochastic", action="store_true",
                        help="확률적 정책으로 평가 (기본 deterministic)")
    parser.add_argument("--algo",       type=str, default="sac",
                        choices=["sac", "ppo"])
    args = parser.parse_args()

    set_random_seed(args.seed)

    if not os.path.exists(args.ckpt):
        print(f"[ERROR] 체크포인트 없음: {args.ckpt}")
        sys.exit(1)

    # ── ROS2 / Gazebo 연결 ─────────────────────────────────────────
    ros = None
    spin_thread = None

    if not args.no_ros:
        rclpy.init()
        ros = ROS2Interface()
        spin_thread = threading.Thread(target=rclpy.spin, args=(ros,), daemon=True)
        spin_thread.start()

        # DDS 피어 재발견 대기
        time.sleep(10.0)
        print("[INFO] Gazebo joint_states 대기 중 (최대 120초)...")
        if not ros.wait_for_joint_states(timeout=120.0):
            print("[ERROR] joint_states 수신 실패. Gazebo 실행 확인.")
            rclpy.shutdown()
            sys.exit(1)
        print("[INFO] joint_states 수신 완료.")
        print("[INFO] XY 스테이지 홈 위치(0, 0)로 이동 중...")
        ros.reset_xy_stage(x=0.0, y=0.0, timeout=8.0)
    else:
        print("[INFO] --no-ros: FK 시뮬레이션으로 평가합니다.")

    # ── 환경 구성 ──────────────────────────────────────────────────
    env = DummyVecEnv([make_env(ros, args.stage, args.seed)])
    env = VecMonitor(env)

    if args.normalize:
        vn_path = args.vecnorm_path
        if vn_path is None:
            ckpt_dir = os.path.dirname(args.ckpt)
            vn_path = os.path.join(ckpt_dir, "vecnormalize.pkl")
        if not os.path.exists(vn_path):
            print(f"[ERROR] vecnormalize.pkl 없음: {vn_path}")
            sys.exit(1)
        env = VecNormalize.load(vn_path, env)
        env.training = False
        env.norm_reward = False
        print(f"[INFO] VecNormalize 로드: {vn_path}")

    # ── 모델 로드 ──────────────────────────────────────────────────
    AlgoCls = SAC if args.algo == "sac" else PPO
    print(f"[INFO] 모델 로드: {args.ckpt}")
    model = AlgoCls.load(args.ckpt, env=env)

    # ── 평가 실행 ──────────────────────────────────────────────────
    det = not args.stochastic
    print(f"\n[INFO] 평가 시작 — stage={args.stage}, episodes={args.episodes}, "
          f"deterministic={det}")
    print("=" * 65)

    skip_coll = _STAGE_KWARGS[args.stage].get("skip_start_collision", False)
    t0 = time.time()
    rewards, lengths, successes = run_eval(
        model, env, args.episodes, deterministic=det,
        skip_start_collision=skip_coll,
    )
    elapsed = time.time() - t0

    # ── 결과 출력 ──────────────────────────────────────────────────
    print("=" * 65)
    print(f"[결과] {args.episodes} 에피소드  ({elapsed:.1f}s)")
    print(f"  성공률       : {successes.mean():.3f}  ({int(successes.sum())}/{args.episodes})")
    print(f"  평균 보상    : {rewards.mean():.2f} ± {rewards.std():.2f}")
    print(f"  평균 스텝수  : {lengths.mean():.1f} ± {lengths.std():.1f}")
    print(f"  최고 보상    : {rewards.max():.2f}")
    print(f"  최저 보상    : {rewards.min():.2f}")

    # ── 결과 저장 ──────────────────────────────────────────────────
    out_dir = os.path.join(os.path.dirname(args.ckpt), "test_results")
    os.makedirs(out_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(out_dir, f"test_{args.stage}_{args.episodes}ep_{ts}.npz")
    np.savez(out_path,
             rewards=rewards, lengths=lengths, successes=successes,
             episodes=args.episodes, stage=args.stage)
    print(f"\n[INFO] 결과 저장: {out_path}")

    # ── 정리 ───────────────────────────────────────────────────────
    if not args.no_ros:
        try:
            ros.destroy_node()
        except Exception:
            pass
        try:
            rclpy.shutdown()
        except Exception:
            pass
        if spin_thread is not None:
            spin_thread.join(timeout=3.0)


if __name__ == "__main__":
    main()
