"""
train.py — rb3_730es_u Gazebo RL 학습 스크립트 (Stable-Baselines3)

================================================================================
[이 파일이 하는 일]
================================================================================
  RobotReachEnv(Gazebo+ROS2) 와 상호작용하며 정책(신경망)을 학습시킴.
  - 알고리즘: SAC 또는 PPO (--algo로 선택)
  - stage: P1 / P2 / P3 / O / FT 단계별 분리 학습 (--stage, P2a는 legacy alias)
  - VecNormalize: obs 정규화 선택 (--normalize)
  - EvalCallback: best 모델 자동 저장
  - CheckpointCallback: 주기적 체크포인트 저장
  - --resume --ckpt: 이어학습 지원

  실행 예:
    # Stage P1 (고정 시작 + 고정 목표)
    python train.py --stage P1 --total-steps 300000

    # 권장 순서: P1 -> P2 -> P3 -> O -> FT
    # Stage O (P3 best 체크포인트 가중치만 이어받아 새 런으로 시작)
    python train.py --stage O --resume \\
        --ckpt runs/sac_P3_seed0_xxx/best_model/best_model.zip

    # TensorBoard
    tensorboard --logdir runs

  검증 포인트:
    - P1/P2/P3: eval/mean_success(success_pos) 상승, term_truncated_ratio 하락
    - O/FT    : eval/mean_success(success_pose) 상승
    - stage 전환은 replay buffer 없이 best_model 가중치만 사용
"""

from __future__ import annotations

import os
import sys
import argparse
import time
import threading
from collections import Counter, deque
from datetime import datetime

import numpy as np
import torch as th

import rclpy
from stable_baselines3 import SAC, PPO
from stable_baselines3.her import HerReplayBuffer
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor, VecNormalize, sync_envs_normalization
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.utils import set_random_seed

from rbpodo_rl.envs.ros2_interface import ROS2Interface
from rbpodo_rl.envs.single_robot_env import RobotReachEnv


# ── 강제 이어학습 (Spyder 등 IDE에서 CLI 없이 쓸 때) ──────────────
FORCE_RESUME     = False
FORCE_RUN_PATH   = r"runs/sac_P_seed0_20260101_000000"
FORCE_CKPT_PATH  = r"runs/sac_P_seed0_20260101_000000/checkpoints/model_300000_steps.zip"
FORCE_NORMALIZE  = False
FORCE_RESET_TS   = False


def _resolve_stage(stage: str | None, reward_mode: str, *, use_her: bool = False) -> str:
    """CLI stage 미지정 시 기존 reward_mode를 stage로 매핑."""
    if use_her:
        return "P1"
    if stage is not None:
        return "P2" if stage == "P2a" else stage
    return {"P": "P1", "O": "O", "FT": "FT"}[reward_mode]


def _stage_reward_mode(stage: str) -> str:
    if stage in ("P1", "P2", "P3"):
        return "P"
    return stage


def _stage_env_kwargs(stage: str, *, use_her: bool = False) -> dict:
    """P1/P2/P3/O/FT 분리 학습용 stage preset. obs 22D (topk=5) 고정."""
    base = dict(topk=5)  # Gazebo 학습: 22D (6+3+3+5+5)
    if stage == "P1":
        return dict(
            **base,
            randomize_start=False,
            goal_fixed_episodes=0,
            goal_sr_threshold=0.95,       # sr>=0.95면 새 목표 랜덤 생성, sr 리셋
            goal_sr_recent_window=50,
            goal_sr_min_episodes=20,
            curriculum_episodes=10_000,
            curriculum_r_start=0.06,
            curriculum_r_end=0.12,
            curriculum_r_min=0.05,
            dq_max_pos=np.deg2rad(3.0),
            dq_max_ori=np.deg2rad(3.0),
            dq_max_pos_scale_3dof=(1.0, 1.5, 1.5),
            pos_abs_weight=0.0,
            progress_weight_pos=30.0,
            time_penalty_weight=0.05,
            stage1_wrist_fixed_steps=1_000_000,
            stage1_wrist_ramp_steps=0,
            ori_angle_start=0.0,
            ori_angle_end=0.0,
        )

    if use_her:
        return dict(
            **base,
            randomize_start=False,
            goal_fixed_episodes=1_000_000,
            curriculum_episodes=10_000,
            curriculum_r_start=0.06,
            curriculum_r_end=0.12,
            curriculum_r_min=0.05,
            dq_max_pos=np.deg2rad(3.0),
            dq_max_ori=np.deg2rad(3.0),
            dq_max_pos_scale_3dof=(1.0, 1.5, 1.5),
            pos_abs_weight=0.0,
            progress_weight_pos=30.0,
            time_penalty_weight=0.05,
            stage1_wrist_fixed_steps=1_000_000,
            stage1_wrist_ramp_steps=0,
            ori_angle_start=0.0,
            ori_angle_end=0.0,
        )

    if stage == "P2":
        return dict(
            **base,
            randomize_start=False,
            goal_fixed_episodes=0,  # P1에서 고정 목표 학습 완료 → P2는 처음부터 랜덤 목표
            max_steps=350,         # 랜덤 목표(멀 수 있음) → 250→350으로 여유
            curriculum_episodes=10_000,
            curriculum_r_start=0.06,
            curriculum_r_end=0.18,
            curriculum_r_min=0.05,
            dq_max_pos=np.deg2rad(3.0),
            dq_max_ori=np.deg2rad(3.0),
            dq_max_pos_scale_3dof=(1.0, 1.5, 1.5),
            pos_abs_weight=0.0,
            progress_weight_pos=30.0,
            time_penalty_weight=0.05,
            stage1_wrist_fixed_steps=1_000_000,
            stage1_wrist_ramp_steps=0,
            ori_angle_start=0.0,
            ori_angle_end=0.0,
        )

    if stage == "P3":
        return dict(
            **base,
            randomize_start=True,
            goal_fixed_episodes=0,
            curriculum_episodes=10_000,
            curriculum_r_start=0.08,
            curriculum_r_end=0.18,
            curriculum_r_min=0.06,
            dq_max_pos=np.deg2rad(3.0),
            dq_max_ori=np.deg2rad(3.0),
            dq_max_pos_scale_3dof=(1.0, 1.5, 1.5),
            pos_abs_weight=0.0,
            progress_weight_pos=30.0,
            time_penalty_weight=0.05,
            stage1_wrist_fixed_steps=1_000_000,
            stage1_wrist_ramp_steps=0,
            ori_angle_start=0.0,
            ori_angle_end=0.0,
        )

    if stage == "O":
        return dict(
            **base,
            randomize_start=True,
            goal_fixed_episodes=0,
            curriculum_episodes=10_000,
            curriculum_r_start=0.08,
            curriculum_r_end=0.18,
            curriculum_r_min=0.06,
            dq_max_pos=np.deg2rad(3.0),
            dq_max_ori=np.deg2rad(3.0),
            stage1_wrist_fixed_steps=0,
            stage1_wrist_ramp_steps=0,
            ori_angle_start=0.0,
            ori_angle_end=np.deg2rad(15.0),
            ori_curriculum_episodes=10_000,
            tol_ori=np.deg2rad(15.0),
        )

    if stage == "FT":
        return dict(
            **base,
            randomize_start=True,
            goal_fixed_episodes=0,
            curriculum_episodes=10_000,
            curriculum_r_start=0.08,
            curriculum_r_end=0.18,
            curriculum_r_min=0.06,
            dq_max_pos=np.deg2rad(3.0),
            dq_max_ori=np.deg2rad(3.0),
            stage1_wrist_fixed_steps=0,
            stage1_wrist_ramp_steps=0,
            ori_angle_start=0.0,
            ori_angle_end=np.deg2rad(60.0),
            ori_curriculum_episodes=10_000,
            tol_ori=np.deg2rad(10.0),
        )

    raise ValueError(f"Unknown stage: {stage}")


def make_env(ros, stage: str, seed: int, auto_advance: bool = False,
             terminate_on_ground_contact: bool = True):
    """SB3 DummyVecEnv 용 환경 생성 함수. ros=None 이면 Gazebo 없이 FK 시뮬레이션."""
    def _init():
        env = RobotReachEnv(
            ros=ros,
            reward_mode=_stage_reward_mode(stage),
            seed=seed,
            auto_advance_mode=auto_advance,
            terminate_on_ground_contact=terminate_on_ground_contact,
            **_stage_env_kwargs(stage),
        )
        return env
    return _init


def make_env_her(ros, stage: str, seed: int, terminate_on_ground_contact: bool = True):
    """HER용 환경. use_her=True → Dict obs + compute_reward."""
    def _init():
        return RobotReachEnv(
            ros=ros,
            reward_mode="P",
            seed=seed,
            auto_advance_mode=False,
            use_her=True,
            terminate_on_ground_contact=terminate_on_ground_contact,
            **_stage_env_kwargs(stage, use_her=True),
        )
    return _init


def _stage_success_key(stage: str) -> str:
    return "success_pos" if stage in ("P1", "P2", "P3") else "success_pose"


class Rew100MeanCallback(BaseCallback):
    """스텝별 보상의 최근 100스텝 롤링 평균을 TensorBoard에 기록."""

    def __init__(self, window: int = 100, verbose: int = 0):
        super().__init__(verbose)
        self.reward_window: deque = deque(maxlen=window)

    def _on_step(self) -> bool:
        rewards = self.locals.get("rewards", None)
        if rewards is not None:
            r = float(np.mean(rewards))
            self.reward_window.append(r)
            if len(self.reward_window) >= 10:
                mean_100 = np.mean(self.reward_window)
                self.logger.record("rollout/rew_100_mean", mean_100)
        return True


class SuccessCallback(BaseCallback):
    """에피소드 종료 시 success_pos, success_pose 비율을 TensorBoard에 기록."""

    def __init__(self, window: int = 100, verbose: int = 0):
        super().__init__(verbose)
        self._sr_pos_buf: deque = deque(maxlen=window)
        self._sr_pose_buf: deque = deque(maxlen=window)
        self._term_cause_buf: deque = deque(maxlen=window)

    def _on_step(self) -> bool:
        dones = self.locals.get("dones", None)
        infos = self.locals.get("infos", None)
        if dones is None or infos is None:
            return True
        for i, done in enumerate(dones):
            if done and i < len(infos):
                info = infos[i]
                if "success_pos" in info:
                    self._sr_pos_buf.append(int(info["success_pos"]))
                if "success_pose" in info:
                    self._sr_pose_buf.append(int(info["success_pose"]))
                if "termination_cause" in info:
                    self._term_cause_buf.append(info["termination_cause"])
        if len(self._sr_pos_buf) >= 5:
            self.logger.record("rollout/sr_pos_mean", np.mean(self._sr_pos_buf))
        if len(self._sr_pose_buf) >= 5:
            self.logger.record("rollout/sr_pose_mean", np.mean(self._sr_pose_buf))
        if len(self._term_cause_buf) >= 10:
            c = Counter(self._term_cause_buf)
            total = len(self._term_cause_buf)
            for cause in ("collision", "success", "truncated"):
                if cause in c:
                    self.logger.record(f"rollout/term_{cause}_ratio", c[cause] / total)
        return True


class SuccessEvalCallback(BaseCallback):
    """평가 reward는 기록하되 best 모델 저장은 성공률 기준으로 수행."""

    def __init__(
        self,
        eval_env,
        *,
        best_model_save_path: str,
        log_path: str,
        eval_freq: int,
        n_eval_episodes: int,
        success_key: str,
        deterministic: bool = True,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.eval_env = eval_env
        self.best_model_save_path = best_model_save_path
        self.log_path = log_path
        self.eval_freq = int(eval_freq)
        self.n_eval_episodes = int(n_eval_episodes)
        self.success_key = success_key
        self.deterministic = bool(deterministic)

        self.best_mean_success = -np.inf
        self.evaluations_timesteps: list[int] = []
        self.evaluations_results: list[np.ndarray] = []
        self.evaluations_lengths: list[np.ndarray] = []
        self.evaluations_successes: list[np.ndarray] = []

    def _run_eval(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rewards, lengths, successes = [], [], []
        obs = None
        print(f"[Eval] {self.n_eval_episodes} 에피소드 평가 중...")
        for _ in range(self.n_eval_episodes):
            obs = self.eval_env.reset()
            done = False
            ep_reward = 0.0
            ep_length = 0
            last_info: dict = {}

            while not done:
                action, _ = self.model.predict(obs, deterministic=self.deterministic)
                obs, reward, dones, infos = self.eval_env.step(action)
                ep_reward += float(np.asarray(reward).reshape(-1)[0])
                ep_length += 1
                done = bool(np.asarray(dones).reshape(-1)[0])
                if infos:
                    last_info = infos[0]

            rewards.append(ep_reward)
            lengths.append(ep_length)
            successes.append(float(bool(last_info.get(self.success_key, False))))

        return (
            np.asarray(rewards, dtype=np.float32),
            np.asarray(lengths, dtype=np.int32),
            np.asarray(successes, dtype=np.float32),
        )

    def _save_eval_log(self):
        os.makedirs(self.log_path, exist_ok=True)
        np.savez(
            os.path.join(self.log_path, "evaluations.npz"),
            timesteps=np.asarray(self.evaluations_timesteps, dtype=np.int64),
            results=np.asarray(self.evaluations_results, dtype=np.float32),
            ep_lengths=np.asarray(self.evaluations_lengths, dtype=np.int32),
            successes=np.asarray(self.evaluations_successes, dtype=np.float32),
        )

    def _on_step(self) -> bool:
        if self.eval_freq <= 0 or self.n_calls % self.eval_freq != 0:
            return True

        try:
            sync_envs_normalization(self.training_env, self.eval_env)
        except Exception:
            pass

        rewards, lengths, successes = self._run_eval()
        mean_reward, std_reward = float(np.mean(rewards)), float(np.std(rewards))
        mean_ep_length, std_ep_length = float(np.mean(lengths)), float(np.std(lengths))
        mean_success = float(np.mean(successes))

        self.evaluations_timesteps.append(self.num_timesteps)
        self.evaluations_results.append(rewards)
        self.evaluations_lengths.append(lengths)
        self.evaluations_successes.append(successes)
        self._save_eval_log()

        print(f"Eval num_timesteps={self.num_timesteps}, episode_reward={mean_reward:.2f} +/- {std_reward:.2f}")
        print(f"Episode length: {mean_ep_length:.2f} +/- {std_ep_length:.2f}")

        self.logger.record("eval/mean_reward", mean_reward)
        self.logger.record("eval/mean_ep_length", mean_ep_length)
        self.logger.record("eval/mean_success", mean_success)

        if mean_success > self.best_mean_success:
            self.best_mean_success = mean_success
            self.model.save(os.path.join(self.best_model_save_path, "best_model"))
            print(f"New best mean success! ({self.success_key}={mean_success:.3f})")

        return True


def _find_existing(candidates: list[str]) -> str | None:
    for p in candidates:
        if p and os.path.exists(p):
            return p
    return None


def main():
    parser = argparse.ArgumentParser(
        description="rb3_730es_u Gazebo RL 학습"
    )

    # ── 학습 ──────────────────────────────────────────────────────
    parser.add_argument("--algo",         type=str, default="sac",
                        choices=["sac", "ppo"])
    parser.add_argument("--stage",        type=str, default=None,
                        choices=["P1", "P2a", "P2", "P3", "O", "FT"],
                        help="분리 학습 단계: P1->P2->P3->O->FT 권장 (P2a는 legacy alias). P1=고정 목표, P2=가까운 랜덤 목표, P3=랜덤 시작, O=자세, FT=미세조정")
    parser.add_argument("--reward-mode",  type=str, default="P",
                        choices=["P", "O", "FT"],
                        help="하위 호환용. 미지정 시 P->P1, O->O, FT->FT stage로 매핑")
    parser.add_argument("--auto-advance", action="store_true",
                        help="구버전 옵션. SAC에서는 단계 분리 학습 권장(기본 비권장)")
    parser.add_argument("--total-steps",  type=int, default=300_000)
    parser.add_argument("--seed",         type=int, default=None,
                        help="재현용 시드. 미지정 시 실행마다 다른 시드 사용")
    parser.add_argument("--log-dir",      type=str, default="runs")
    parser.add_argument("--eval-freq",    type=int, default=20_000,
                        help="평가 간격(스텝). Gazebo 비용 고려해 20k 권장")
    parser.add_argument("--eval-episodes",type=int, default=30,
                        help="평가 에피소드 수. 10→30: 성공률 분해능 0.1→0.033")
    parser.add_argument("--save-freq",    type=int, default=50_000)
    parser.add_argument("--normalize",    action="store_true",
                        help="VecNormalize로 obs 정규화")
    parser.add_argument("--her",         action="store_true",
                        help="HER(Hindsight Experience Replay) 사용. SAC 전용, P 모드, 처음부터 학습")

    # ── 이어학습 ──────────────────────────────────────────────────
    parser.add_argument("--resume",    action="store_true")
    parser.add_argument("--run-path",  type=str, default=None,
                        help="기존 런 폴더 경로")
    parser.add_argument("--ckpt",      type=str, default=None,
                        help="체크포인트 .zip 경로")
    parser.add_argument("--load-replay-buffer", action="store_true",
                        help="이어학습 시 replay buffer도 함께 로드 (같은 stage 재개 시에만 권장)")
    parser.add_argument("--reset-timesteps", action="store_true",
                        help="TensorBoard 타임스텝 0부터 재시작")
    parser.add_argument("--no-ros", action="store_true",
                        help="Gazebo 없이 FK 시뮬레이션만으로 학습 (테스트용)")
    parser.add_argument("--eval-no-ros", action="store_true",
                        help="평가만 FK 시뮬레이션 (Gazebo 없음). 학습은 Gazebo, 평가는 즉시 → 빠름")
    parser.add_argument("--eval-final-only", action="store_true",
                        help="학습 중 평가 생략, 마지막에만 100 에피소드 평가")

    args = parser.parse_args()

    # HER 모드: SAC 전용, P 모드, 처음부터 학습 (기존 모델과 구조 불일치)
    if args.her:
        args.algo = "sac"
        args.reward_mode = "P"
        if args.resume:
            print("[ERROR] --her 사용 시 --resume 불가. HER는 Dict obs + MultiInputPolicy로 기존 모델과 호환되지 않습니다.")
            sys.exit(1)

    if args.auto_advance:
        print("[WARN] --auto-advance 는 SAC replay buffer 오염 위험으로 비권장입니다.")
        print("[WARN] P/O/FT는 별도 런으로 분리해서 학습하세요. 현재 실행에서는 auto-advance를 무시합니다.")
        args.auto_advance = False

    # Spyder 등에서 FORCE_RESUME=True 이면 위 값으로 오버라이드
    if FORCE_RESUME:
        args.algo         = "sac"
        args.resume       = True
        args.run_path     = FORCE_RUN_PATH
        args.ckpt         = FORCE_CKPT_PATH
        args.normalize    = FORCE_NORMALIZE
        args.reset_timesteps = FORCE_RESET_TS

    resolved_stage = _resolve_stage(args.stage, args.reward_mode, use_her=args.her)
    args.reward_mode = _stage_reward_mode(resolved_stage)

    seed = args.seed if args.seed is not None else int(time.time() * 1000) % (2**31)
    set_random_seed(seed)
    print(f"[INFO] 시드: {seed}")

    # ── 런 폴더 설정 ───────────────────────────────────────────────
    if args.run_path:
        run_path = args.run_path
        run_name = os.path.basename(run_path.rstrip("/\\"))
    else:
        run_id   = datetime.now().strftime("%Y%m%d_%H%M%S")
        mode_suffix = "HER" if args.her else resolved_stage
        run_name = f"{args.algo}_{mode_suffix}_seed{seed}_{run_id}"
        run_path = os.path.join(args.log_dir, run_name)

    tb_path   = os.path.join(run_path, "tb")
    ckpt_path = os.path.join(run_path, "checkpoints")
    best_path = os.path.join(run_path, "best_model")
    for p in (run_path, tb_path, ckpt_path, best_path):
        os.makedirs(p, exist_ok=True)

    # ── ROS2 초기화 (--no-ros 이면 건너뜀) ────────────────────────
    ros         = None
    spin_thread = None

    if not args.no_ros:
        rclpy.init()
        ros = ROS2Interface()

        spin_thread = threading.Thread(target=rclpy.spin, args=(ros,), daemon=True)
        spin_thread.start()

        print("[INFO] Gazebo joint_states 대기 중...")
        if not ros.wait_for_joint_states(timeout=30.0):
            print("[ERROR] joint_states 수신 실패. Gazebo 실행 확인.")
            rclpy.shutdown()
            sys.exit(1)
        print("[INFO] joint_states 수신 완료.")
    else:
        print("[INFO] --no-ros 모드: Gazebo 없이 FK 시뮬레이션으로 학습합니다.")

    # ── 환경 구성 ─────────────────────────────────────────────────
    # 학습: 바닥 접촉 시 종료 안 함 (패널티만) → 목표 도달 경험 확보
    # 평가: 바닥 접촉 시 종료 → 실제 로봇 배포 시 안전 조건 반영
    # --eval-no-ros: 평가만 FK 시뮬레이션 (Gazebo 안 씀) → 수 초 내 완료
    eval_ros = None if (args.eval_no_ros and not args.no_ros) else ros
    if args.eval_no_ros and not args.no_ros:
        print("[INFO] 평가 env: FK 전용 (Gazebo 없음) → 빠른 평가")
    print("[INFO] 학습 env: terminate_on_ground_contact=False (패널티만)")
    print("[INFO] 평가 env: terminate_on_ground_contact=True (바닥 접촉 시 종료)")
    if args.her:
        train_env = DummyVecEnv([make_env_her(ros, resolved_stage, seed, terminate_on_ground_contact=False)])
        eval_env  = DummyVecEnv([make_env_her(eval_ros, resolved_stage, seed + 10_000, terminate_on_ground_contact=True)])
    else:
        train_env = DummyVecEnv([make_env(ros, resolved_stage, seed,
                                          auto_advance=args.auto_advance,
                                          terminate_on_ground_contact=False)])
        eval_env  = DummyVecEnv([make_env(eval_ros, resolved_stage, seed + 10_000,
                                          auto_advance=False,
                                          terminate_on_ground_contact=True)])
    train_env = VecMonitor(train_env)
    eval_env  = VecMonitor(eval_env)

    # ── VecNormalize ──────────────────────────────────────────────
    if args.her and args.normalize:
        print("[WARN] --her 사용 시 VecNormalize는 Dict obs에서 미지원. normalize 비활성화.")
        args.normalize = False
    if args.normalize:
        if args.resume:
            vn_path = _find_existing([
                os.path.join(ckpt_path, "vecnormalize.pkl"),
                os.path.join(run_path,  "vecnormalize.pkl"),
            ])
            if vn_path is None:
                raise FileNotFoundError("VecNormalize 활성화됐으나 vecnormalize.pkl 없음.")
            train_env = VecNormalize.load(vn_path, train_env)
            train_env.training = True
            train_env.norm_reward = False
            eval_env = VecNormalize.load(vn_path, eval_env)
            eval_env.training = False
            eval_env.norm_reward = False
        else:
            train_env = VecNormalize(train_env, norm_obs=True, norm_reward=False, clip_obs=10.0)
            eval_env  = VecNormalize(eval_env,  norm_obs=True, norm_reward=False, clip_obs=10.0)
            eval_env.training  = False
            eval_env.norm_reward = False

    # ── 콜백 ─────────────────────────────────────────────────────
    checkpoint_cb = CheckpointCallback(
        save_freq=max(args.save_freq, 1),
        save_path=ckpt_path,
        name_prefix="model",
        save_replay_buffer=True,
        save_vecnormalize=True,
    )
    eval_freq = args.total_steps if args.eval_final_only else max(args.eval_freq, 1)
    eval_episodes = 100 if args.eval_final_only else args.eval_episodes
    if args.eval_final_only:
        print(f"[INFO] 평가: 학습 종료 시 1회만, {eval_episodes} 에피소드")
    eval_cb = SuccessEvalCallback(
        eval_env,
        best_model_save_path=best_path,
        log_path=os.path.join(run_path, "eval"),
        eval_freq=eval_freq,
        n_eval_episodes=eval_episodes,
        success_key=_stage_success_key(resolved_stage),
        deterministic=True,
    )
    rew100_cb = Rew100MeanCallback(window=100)
    success_cb = SuccessCallback(window=100)

    # ── 모델 생성 또는 로드 ────────────────────────────────────────
    algo_cls = SAC if args.algo == "sac" else PPO

    if args.resume:
        if not args.ckpt:
            raise ValueError("--resume 에는 --ckpt 가 필요합니다.")
        if not os.path.exists(args.ckpt):
            raise FileNotFoundError(f"체크포인트 없음: {args.ckpt}")

        print(f"[INFO] 이어학습: {args.ckpt}")
        model = algo_cls.load(
            args.ckpt,
            env=train_env,
            verbose=1,
            tensorboard_log=tb_path,
            seed=seed,
        )

        # SAC 이어학습: ent_coef="auto" 상태를 그대로 이어받음
        # (이전 코드의 fixed_ent=0.01 강제 설정은 SAC 자동 엔트로피 기능을 막으므로 제거)
        if args.algo == "sac":
            rb_path = args.ckpt.replace(".zip", "_replay_buffer.pkl")
            if args.load_replay_buffer:
                if os.path.exists(rb_path):
                    print(f"[INFO] 재생 버퍼 로드: {rb_path}")
                    model.load_replay_buffer(rb_path)
                else:
                    print("[WARN] 재생 버퍼 없음. 가중치만 이어서 학습합니다.")
            else:
                print("[INFO] 분리 stage 학습: replay buffer는 로드하지 않고 가중치만 이어받습니다.")
    else:
        if args.her:
            print("[INFO] HER 모드: HerReplayBuffer + MultiInputPolicy")
            model = SAC(
                policy="MultiInputPolicy",
                env=train_env,
                replay_buffer_class=HerReplayBuffer,
                replay_buffer_kwargs=dict(
                    n_sampled_goal=4,
                    goal_selection_strategy="future",
                ),
                verbose=1,
                tensorboard_log=tb_path,
                seed=seed,
                learning_rate=3e-4,
                buffer_size=300_000,
                batch_size=256,
                tau=0.005,
                gamma=0.99,
                train_freq=1,
                gradient_steps=4,   # Gazebo 스텝이 느려 GPU 유휴 → 스텝당 복수 gradient
                learning_starts=5_000,
                ent_coef="auto",    # SAC 핵심: 엔트로피 자동 조절로 탐험/수렴 균형
                policy_kwargs=dict(net_arch=[256, 256]),
            )
        elif args.algo == "sac":
            model = SAC(
                policy="MlpPolicy",
                env=train_env,
                verbose=1,
                tensorboard_log=tb_path,
                seed=seed,
                learning_rate=3e-4,
                buffer_size=300_000,
                batch_size=256,
                tau=0.005,
                gamma=0.99,
                train_freq=1,
                gradient_steps=4,   # Gazebo 스텝이 느려 GPU 유휴 → 스텝당 복수 gradient
                learning_starts=5_000,
                ent_coef="auto",    # SAC 핵심: 엔트로피 자동 조절로 탐험/수렴 균형
                policy_kwargs=dict(net_arch=[256, 256]),
            )
        else:
            model = PPO(
                policy="MlpPolicy",
                env=train_env,
                verbose=1,
                tensorboard_log=tb_path,
                seed=seed,
                learning_rate=3e-4,
                n_steps=2048,
                batch_size=256,
                gamma=0.99,
                gae_lambda=0.95,
                clip_range=0.2,
                ent_coef=0.0,
                policy_kwargs=dict(net_arch=[256, 256]),
            )

    # ── 학습 ─────────────────────────────────────────────────────
    print(f"[INFO] Run   : {run_name}")
    print(f"[INFO] Logs  : {run_path}")
    mode_str = "HER" if args.her else f"stage={resolved_stage}, reward_mode={args.reward_mode}"
    print(f"[INFO] Mode  : {mode_str}, algo={args.algo}")
    print(f"[INFO] Total : {args.total_steps:,} steps")
    t0 = time.time()

    try:
        model.learn(
            total_timesteps=args.total_steps,
            callback=[checkpoint_cb, eval_cb, rew100_cb, success_cb],
            progress_bar=True,
            tb_log_name=run_name,
            reset_num_timesteps=args.reset_timesteps,
        )
    finally:
        # 학습 중단/완료 모두 모델 저장 보장
        final_path = os.path.join(run_path, "final_model.zip")
        model.save(final_path)
        print(f"[INFO] 최종 모델: {final_path}")

        if args.normalize:
            vn_out = os.path.join(run_path, "vecnormalize.pkl")
            train_env.save(vn_out)
            print(f"[INFO] VecNormalize: {vn_out}")

        elapsed = time.time() - t0
        print(f"[INFO] 완료. 경과 시간: {elapsed:.1f}s")

        # ROS2 정리
        if not args.no_ros:
            rclpy.shutdown()
            if spin_thread is not None:
                spin_thread.join(timeout=3.0)


if __name__ == "__main__":
    main()
