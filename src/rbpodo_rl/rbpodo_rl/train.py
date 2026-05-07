"""
train.py — rb3_730es_u 테이블 Reach 강화학습 학습 스크립트 (Stable-Baselines3)

================================================================================
[이 파일이 하는 일]
================================================================================
  RobotReachEnv(Gazebo+ROS2) 와 상호작용하며 정책(신경망)을 학습시킴.
  - 알고리즘: SAC (권장)
  - stage: RT1 / RT2 단계별 분리 학습 (--stage)
  - VecNormalize: obs 정규화 선택 (--normalize)
  - EvalCallback: best 모델 자동 저장
  - CheckpointCallback: 주기적 체크포인트 저장
  - --resume --ckpt: 이어학습 지원

  [커리큘럼 설계: 테이블 Reach + 장애물 회피]
    RT1  고정 시작, 테이블 가장자리 목표(0.12→0.25m 폭 커리큘럼)
         장애물 인식 학습, 쉬운 목표부터 시작
    RT2  랜덤 시작, 테이블 전체 영역, 장애물 회피 심화

  실행 예:
    python train.py --stage RT1 --total-steps 500000
    python train.py --stage RT2 --resume --ckpt runs/sac_RT1_xxx/best_model/best_model.zip --total-steps 600000
    python train.py --stage PLACE --total-steps 400000
    # PLACE 새 학습: --resume/--ckpt 없음 (구 RT2 zip은 obs 26D 등으로 현재 29D와 불일치 시 로드 불가)
    # PLACE: thong 중심 TCP(빨간)→목표2(초록), TCP z 원추·시간패널티로 빠른 이동 유도

    # TensorBoard
    tensorboard --logdir runs

  검증 포인트:
    - RT1/RT2/RT3: eval/mean_success(success_pose, 위치+방향) 상승
    - term_ext_coll_ratio 하락 (장애물 충돌 감소)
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


_VALID_STAGES = ("RT1", "RT2", "RT3", "PLACE")


def _resolve_stage(stage: str | None) -> str:
    """CLI stage 미지정 시 기본값 RT1."""
    if stage is not None:
        return stage
    return "RT1"


# ── 스테이지 환경 파라미터 ────────────────────────────────────────────

def _LEGACY_stage_wp_kwargs(stage: str) -> dict:   # 하위 호환용 보존 (미사용)
    """WP1/WP2 웨이포인트 환경 파라미터 프리셋.

    서브태스크 1개(Reach)만 두고, 논문처럼 “한 구간에 스텝을 충분히” 주려면
    max_waypoints 를 50 이상 두는 편이 안전 (Δq 350스텝 실패는 호라이즌만 문제가 아님).

    WP1: 고정 시작, 가까운 목표 — 최대 50회 결정/에피소드, 이동시간 짧게
    WP2: 랜덤 시작, 전체 workspace — 최대 60회
    """
    # ── 보상 스케일 설계 기준 ──────────────────────────────────────
    # 성공률 0 방지: IK 완화 + tol_pos 완화 + 초반 가까운 목표(easy_goal)
    _WP_REWARD = dict(
        success_bonus=25.0,
        collision_penalty=12.0,
        progress_weight=8.0,
        pos_abs_weight=0.1,
        time_penalty_weight=0.3,
        safety_weight=0.5,
        safe_margin=0.03,
        ik_tol=0.035,       # 0.02→0.035: scipy IK 성공률 ↑
        ik_max_iter=180,    # 반복 ↑
        tol_pos=0.07,       # Gazebo/FK 오차·짧은 에피소드 여유 (기본 0.05)
    )

    if stage == "WP1":
        return dict(
            **_WP_REWARD,
            max_waypoints=50,   # 한 Reach 서브태스크당 RL 스텝 상한 (논문 구간당 50스텝과 동일 오더)
            max_wp_dist=0.10,
            move_duration=0.5,  # 50×0.5s ≈ 25s/에피소드 상한 (1.5s×50이면 너무 김)
            randomize_start=False,
            curriculum_r_start=0.10,
            curriculum_r_end=0.35,
            curriculum_episodes=3_000,
            curriculum_r_min=0.08,
            # 처음 2000 에피소드: 목표를 TCP에서 최대 14cm 이내로만 → 성공 경험 확보
            easy_goal_episodes=2_000,
            easy_goal_r_max=0.14,
        )

    if stage == "WP2":
        return dict(
            **_WP_REWARD,
            max_waypoints=60,
            max_wp_dist=0.12,
            move_duration=0.5,
            randomize_start=True,
            curriculum_r_start=0.15,
            curriculum_r_end=0.55,
            curriculum_episodes=3_000,
            curriculum_r_min=0.10,
        )

    raise ValueError(f"Unknown stage: {stage}")


def _stage_env_kwargs(stage: str) -> dict:
    """RT1/RT2 테이블 Reach 환경 파라미터 프리셋.

    [테이블 Reach + 장애물 회피 커리큘럼]
    RT1: 고정 시작, 테이블 가장자리 목표 (y_delta 0.12→0.25)
    RT2: 랜덤 시작, 테이블 전체 영역
    """
    _REWARD = dict(
        progress_weight=40.0,    # ↑ (10→40): 진행 보상이 패널티보다 확실히 커야 목표 지향 학습됨
        success_bonus=50.0,      # ↑ (25→50): 성공에 강한 신호
        self_collision_penalty=8.0,
        self_safe_margin=0.03,
        self_safety_weight=0.1,  # ↓ (0.4→0.1): soft 충돌 패널티 줄여서 탐색 덜 억제
        ext_collision_penalty=8.0,
        ext_safety_weight=0.1,   # ↓ (0.3→0.1)
        singularity_weight=0.5,  # ↓ (1.2→0.5): 초기엔 목표 접근 우선
        singularity_mu_soft=0.028,
        time_penalty_weight=0.0,
        # action_l2 / action_smooth 는 RT1·RT2·RT3 각 dict 에서만 지정
        # (_REWARD 에 넣으면 **스프레드와 키가 겹쳐 TypeError)
    )

    if stage == "RT1":
        return dict(
            **_REWARD,
            goal_table="table2",
            y_delta_start=0.12,
            y_delta_end=0.25,
            z_min_start=0.28,
            z_min_end=0.13,
            curriculum_episodes=3_000,
            sr_advance_thresh=0.65,
            max_steps=500,
            tol_pos=0.05,
            tol_ori=0.35,                  # 방향 성공 허용 오차 (rad)
            topk=5,
            # dq_max/ddq_max: 기본 None → joint.yaml URDF velocity×step_sleep
            adaptive_dq_scale=True,
            adaptive_dq_dist_ref=0.20,
            adaptive_dq_min_scale=0.40,
            adaptive_dq_max_scale=2.5,     # ↓ (3.0→2.5): 급격한 점프 억제
            # 방향 학습: HOME_Q 고정 방향 목표 (RT1은 위치 먼저 학습)
            goal_ori_mode="fixed",
            ori_progress_weight=3.0,
            # 액션 부드러움 보상: 급격한 관절 변화 패널티
            action_smooth_weight=0.005,
            action_l2_weight=0.001,
            randomize_start=False,
            terminate_on_ext_coll=False,  # 외부 충돌은 패널티만, 에피소드 유지
            # 자기 충돌 하드 시 에피소드 종료 (기본 True, 명시)
            terminate_on_self_coll=True,
            # TCP z 하드 종료: tcp_min_z보다 이 값만큼 더 내려갔을 때만 (노이즈 완화)
            tcp_floor_terminate_margin=0.008,
            # 자기충돌 하드 판정 완화 (종료는 끄더라도 패널티 임계에 사용)
            self_coll_tol=-0.025,
            # FK 작업공간 박스 이탈만으로 종료하지 않음 (시각상 정상인데 ws 오판 방지)
            terminate_on_ws_coll=False,
        )

    if stage == "RT2":
        # 좁은 범위 + 랜덤 시작 → RT3에서 전체 워크스페이스로 확장
        # y_delta: RT1 최종(0.25)에서 시작해 0.30까지만 확장
        return dict(
            **_REWARD,
            goal_table="table2",
            y_delta_start=0.20,
            y_delta_end=0.30,
            z_min_start=0.13,
            z_min_end=0.13,
            curriculum_episodes=2_000,
            sr_advance_thresh=0.70,
            max_steps=500,
            tol_pos=0.05,
            tol_ori=0.30,                  # RT2: 방향 허용 오차 강화
            topk=5,
            adaptive_dq_scale=True,
            adaptive_dq_dist_ref=0.20,
            adaptive_dq_min_scale=0.30,
            adaptive_dq_max_scale=2.20,
            # RT2: 에피소드마다 HOME_Q ±1.0 rad 범위 랜덤 방향 목표
            goal_ori_mode="random",
            goal_ori_angle_max=1.0,        # ≈ ±57° — 중간 난이도
            ori_progress_weight=6.0,
            action_smooth_weight=0.005,
            action_l2_weight=0.001,
            randomize_start=True,
            q0_safe_threshold=0.03,
            terminate_on_ext_coll=False,  # 랜덤 시작, 초반 충돌 잦음 → 패널티만
        )

    if stage == "PLACE":
        # 보상: 진행+위치성공+성공 시 빨리 도착 보너스(r_demo7_fast)−시간+충돌 등
        # _REWARD 와 키 중복 시 dict(kw...) 가 TypeError → 먼저 베이스 후 오버라이드
        return {
            **_REWARD,
            **dict(
                goal_mode="demo7_place",
                randomize_start=False,
                # Longer controller segments make Gazebo motion smoother; velocity fraction
                # below keeps per-step joint delta close to the old 0.12s setting.
                step_sleep=0.24,
                urdf_velocity_use_fraction=0.21,
                progress_weight=28.0,
                time_penalty_weight=0.20,
                success_bonus=120.0,
                demo7_success_time_bonus_scale=160.0,
                demo7_dist_shaping_weight=1.0,
                demo7_use_safe_region=True,
                demo7_safe_side_x_min=0.12,
                demo7_safe_y_max=0.0,
                demo7_safe_z_min=0.42,
                demo7_safe_robot2_clearance_m=0.12,
                demo7_safe_region_bonus=8.0,
                demo7_safe_final_progress_weight=1.0,
                demo7_base_heading_weight=0.0,
                demo7_base_heading_penalty_weight=0.0,
                demo7_base_turn_weight=14.0,
                demo7_base_turn_penalty_weight=2.0,
                # TABLE2(-Y)에서 TABLE1(+Y)로 갈 때 robot2가 있는 -X 쪽으로 바로 돌지 말고,
                # +X 쪽 안전 arc를 선호하되, 모든 step에서 초록공/Y지그(X≈0,+Y) 접근 보상을 유지한다.
                demo7_base_turn_direction=1.0,
                demo7_base_turn_target_deg=75.0,
                demo7_base_turn_phase_until_deg=45.0,
                demo7_base_turn_phase_bonus=18.0,
                demo7_base_turn_goal_progress_start_deg=0.0,
                demo7_base_turn_goal_progress_weight=1.0,
                demo7_base_turn_action_bias=0.35,
                demo7_base_turn_drive_min_robot2_clearance_m=0.0,
                demo7_sector_exit_bonus=12.0,
                demo7_robot2_clearance_margin_m=0.34,
                demo7_robot2_clearance_weight=24.0,
                demo7_final_progress_multiplier=7.0,
                demo7_final_xy_progress_multiplier=3.0,
                demo7_final_x_progress_multiplier=1.2,
                demo7_final_y_progress_multiplier=3.2,
                demo7_final_z_progress_multiplier=4.0,
                demo7_final_near_bonus_radius_m=0.45,
                demo7_final_near_bonus=10.0,
                demo7_carried_axis_align_weight=8.0,
                demo7_carried_axis_align_radius_m=0.45,
                demo7_carried_axis_success_dot=0.90,
                demo7_endpoint_align_weight=100.0,
                demo7_endpoint_success_tol_m=0.060,
                demo7_wrist3_dq_scale=0.12,
                demo7_wrist3_step_weight=10.0,
                demo7_wrist3_deviation_weight=1.0,
                demo7_elbow_q3_max_rad=-0.25,
                # G2 is on TABLE1(+Y), so avoid fixed global quadrants. Instead,
                # use the start-facing 12->3 o'clock wedge with a small start grace radius.
                demo7_forbid_task_xy_sector=False,
                demo7_forbid_sector_x_min=0.0,
                demo7_forbid_sector_y_min=0.0,
                demo7_forbid_start_clock_sector=True,
                demo7_forbid_start_sector_grace_m=0.070,
                demo7_forbid_start_robot2_gap=False,
                demo7_forbid_gap_start_margin_m=0.045,
                demo7_forbid_gap_robot2_margin_m=0.080,
                demo7_forbid_sector_penalty=14.0,
                demo7_goal_tool_z_cone_deg=20.0,
                demo7_goal_tool_z_center_fk=np.array([0.0, 0.0, -1.0], dtype=np.float64),
                demo7_forbid_tool_z_sky=True,
                demo7_tool_z_max_sky_dot=-0.85,
                # G2 근처에서는 TCP가 TABLE1(+Y) 쪽 앞을 볼 수 있게 tool-z hard cone을 완화한다.
                demo7_tool_z_relax_radius_m=0.65,
                demo7_tool_z_relax_center_fk=np.array([0.0, 1.0, 0.0], dtype=np.float64),
                demo7_tool_z_relax_cone_deg=60.0,
                demo7_tool_z_relax_max_sky_dot=0.20,
                gripper_cylinder_length_m=0.21,
                gripper_cylinder_radius_m=0.020,
                gripper_cylinder_axis_sign=1.0,
                carried_object_length_m=0.40,
                carried_object_radius_m=0.025,
                carried_object_sag_m=0.020,
                carried_object_axis_index=1,
                carried_object_axis_sign=1.0,
                self_safety_weight=0.25,
                ext_safety_weight=0.85,
                ext_coll_tol=0.0,
                ori_progress_weight=0.0,
                action_smooth_weight=0.0,
                action_l2_weight=0.0,
                singularity_weight=0.0,
                singular_zone_weight=0.0,
                tol_pos=0.045,
                max_steps=420,
                goal_ori_mode="fixed",
                terminate_on_self_coll=False,
                terminate_on_ext_coll=False,
                terminate_on_ws_coll=False,
                terminate_on_tcp_floor=False,
                terminate_on_singular_zone=False,
                q0_require_task_tcp_box=False,
                tcp_floor_terminate_margin=0.008,
                tcp_floor_penalty=18.0,
                tcp_floor_weight=1.2,
            ),
        }

    if stage == "RT3":
        # 테이블 기반(y_delta 0.25m) 대신 로봇 워크스페이스 전체를 커버하는
        # free-space 목표 샘플링. _reachable() 필터로 IK 불가 점 자동 제거.
        #   x: (-0.25, 0.55)  — 테이블 x 범위 + 여유 (ROBOT2 x 영역 -0.55~-0.34 회피)
        #   y: (-0.65, 0.65)  — 테이블 1·2 안쪽까지 (테이블 너머 X)
        #   z: ( 0.13, 0.75)  — 테이블 위(0.109m) ~ 어깨 높이
        return dict(
            **_REWARD,
            goal_workspace={
                "x": (-0.25, 0.55),
                "y": (-0.65,  0.65),
                "z": ( 0.13,  0.75),
            },
            curriculum_episodes=1_000,
            sr_advance_thresh=0.70,
            max_steps=500,
            tol_pos=0.05,
            tol_ori=0.25,                  # RT3: 방향 허용 오차 더 강화
            topk=5,
            adaptive_dq_scale=True,
            adaptive_dq_dist_ref=0.20,
            adaptive_dq_min_scale=0.30,
            adaptive_dq_max_scale=2.20,
            # RT3: 전 방향 랜덤 목표 (최대 난이도)
            goal_ori_mode="random",
            goal_ori_angle_max=np.pi,      # 완전 랜덤 (0 ~ 180°)
            ori_progress_weight=10.0,
            action_smooth_weight=0.005,
            action_l2_weight=0.001,
            randomize_start=True,
            q0_safe_threshold=0.03,
            # RT3: 워크스페이스가 넓어 테이블 근처에서 시작할 확률 증가
            # → 외부 장애물 클리어런스를 RT2(0.022m)보다 크게 설정
            q0_ext_clearance=0.05,
            skip_start_collision=True,
            terminate_on_ext_coll=False,  # 외부 충돌은 패널티만, 에피소드 유지
        )

    raise ValueError(f"Unknown stage: {stage}. 유효: {_VALID_STAGES}")


def make_env(ros, stage: str, seed: int):
    """SB3 DummyVecEnv 용 환경 생성 함수. ros=None 이면 Gazebo 없이 FK 시뮬레이션."""
    def _init():
        return RobotReachEnv(
            ros=ros,
            seed=seed,
            **_stage_env_kwargs(stage),
        )
    return _init


def _stage_success_key(stage: str) -> str:
    """에피소드 성공 = 위치·방향 동시 만족 (RobotReachEnv.info)."""
    return "success_pose"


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
    """에피소드 종료 시 success, 충돌률 등을 TB에 기록.

    ``goal_mode=demo7_place``(PLACE) 는 성공이 **위치만**이라 ``ori_err`` 는 목표(초록) R
    기준 **참고값**이며, 빠른 도착을 보려면 ``ep_elapsed_s``(스텝×``step_sleep``) 쪽이 맞다.
    """

    def __init__(self, window: int = 100, verbose: int = 0):
        super().__init__(verbose)
        self._sr_pos_buf: deque      = deque(maxlen=window)
        self._sr_pose_buf: deque     = deque(maxlen=window)
        self._ori_err_buf: deque     = deque(maxlen=window)
        self._ep_time_buf: deque     = deque(maxlen=window)
        self._carried_clear_buf: deque = deque(maxlen=window)
        self._self_coll_buf: deque   = deque(maxlen=window)
        self._ext_coll_buf: deque    = deque(maxlen=window)
        self._tcp_floor_buf: deque   = deque(maxlen=window)
        self._ws_coll_buf: deque     = deque(maxlen=window)
        self._trunc_buf: deque       = deque(maxlen=window)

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
                if "ep_elapsed_s" in info:
                    self._ep_time_buf.append(float(info["ep_elapsed_s"]))
                if "carried_min_clearance" in info:
                    self._carried_clear_buf.append(float(info["carried_min_clearance"]))
                # PLACE: 위치만 성공이면 방향(ori)은 목표 R 대비 참고일 뿐, 지표는 혼란을 줄이기 생략
                if info.get("goal_mode") != "demo7_place" and "ori_err" in info:
                    self._ori_err_buf.append(float(info["ori_err"]))
                if "term_self_coll" in info:
                    self._self_coll_buf.append(int(info["term_self_coll"]))
                if "term_ext_coll" in info:
                    self._ext_coll_buf.append(int(info["term_ext_coll"]))
                if "term_tcp_floor" in info:
                    self._tcp_floor_buf.append(int(info["term_tcp_floor"]))
                if "term_ws_coll" in info:
                    self._ws_coll_buf.append(int(info["term_ws_coll"]))
                if "term_truncated" in info:
                    self._trunc_buf.append(int(info["term_truncated"]))
        if len(self._sr_pos_buf) >= 5:
            self.logger.record("rollout/sr_pos_mean",      float(np.mean(self._sr_pos_buf)))
        if len(self._sr_pose_buf) >= 5:
            self.logger.record("rollout/sr_pose_mean",     float(np.mean(self._sr_pose_buf)))
        if len(self._ep_time_buf) >= 5:
            self.logger.record(
                "rollout/ep_elapsed_s_mean", float(np.mean(self._ep_time_buf))
            )
        if len(self._ori_err_buf) >= 5:
            self.logger.record("rollout/ori_err_mean",     float(np.mean(self._ori_err_buf)))
        if len(self._carried_clear_buf) >= 5:
            self.logger.record(
                "rollout/carried_min_clearance_mean",
                float(np.mean(self._carried_clear_buf)),
            )
        if len(self._self_coll_buf) >= 5:
            self.logger.record("rollout/self_coll_rate",   float(np.mean(self._self_coll_buf)))
        if len(self._ext_coll_buf) >= 5:
            self.logger.record("rollout/ext_coll_rate",    float(np.mean(self._ext_coll_buf)))
        if len(self._tcp_floor_buf) >= 5:
            self.logger.record("rollout/tcp_floor_term_rate", float(np.mean(self._tcp_floor_buf)))
        if len(self._ws_coll_buf) >= 5:
            self.logger.record("rollout/ws_coll_rate",     float(np.mean(self._ws_coll_buf)))
        if len(self._trunc_buf) >= 5:
            self.logger.record("rollout/truncated_rate",   float(np.mean(self._trunc_buf)))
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
                        choices=list(_VALID_STAGES),
                        help="RT1/RT2/RT3 테이블 Reach, PLACE=thong TCP→목표2(빠른경로)")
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
    # ── 이어학습 ──────────────────────────────────────────────────
    parser.add_argument("--resume",    action="store_true")
    parser.add_argument("--run-path",  type=str, default=None,
                        help="기존 런 폴더 경로")
    parser.add_argument("--ckpt",      type=str, default=None,
                        help="체크포인트 .zip 경로")
    parser.add_argument("--load-replay-buffer", action="store_true",
                        help="이어학습 시 replay buffer도 함께 로드")
    parser.add_argument("--reset-timesteps", action="store_true",
                        help="TensorBoard 타임스텝 0부터 재시작")
    parser.add_argument("--no-ros", action="store_true",
                        help="Gazebo 없이 FK 시뮬레이션만으로 학습 (테스트/디버그용)")
    parser.add_argument("--eval-no-ros", action="store_true",
                        help="평가만 FK 시뮬레이션. 학습은 Gazebo, 평가는 즉시 → 빠름")
    parser.add_argument("--eval-final-only", action="store_true",
                        help="학습 중 평가 생략, 마지막에만 100 에피소드 평가")

    args = parser.parse_args()

    # Spyder 등에서 FORCE_RESUME=True 이면 위 값으로 오버라이드
    if FORCE_RESUME:
        args.algo         = "sac"
        args.resume       = True
        args.run_path     = FORCE_RUN_PATH
        args.ckpt         = FORCE_CKPT_PATH
        args.normalize    = FORCE_NORMALIZE
        args.reset_timesteps = FORCE_RESET_TS

    resolved_stage = _resolve_stage(args.stage)

    seed = args.seed if args.seed is not None else int(time.time() * 1000) % (2**31)
    set_random_seed(seed)
    print(f"[INFO] 시드: {seed}")

    # ── 런 폴더 설정 ───────────────────────────────────────────────
    if args.run_path:
        run_path = args.run_path
        run_name = os.path.basename(run_path.rstrip("/\\"))
    else:
        run_id   = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_name = f"{args.algo}_{resolved_stage}_seed{seed}_{run_id}"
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

        # ROS2 노드 로그를 ERROR 수준으로 올려 INFO/WARN 이 progress bar 를 깨뜨리지 않게 함.
        # `import rclpy.logging` 은 main() 스코프에서 rclpy 를 로컬로 만들어
        # 그보다 위의 rclpy.init() 에서 UnboundLocalError 가 난다.
        # → `from rclpy import logging as _` 로 서브모듈만 가져온다.
        try:
            from rclpy import logging as rcl_logging

            rcl_logging.set_logger_level(
                ros.get_logger().name,
                rcl_logging.LoggingSeverity.ERROR,
            )
        except Exception:
            pass

        spin_thread = threading.Thread(target=rclpy.spin, args=(ros,), daemon=True)
        spin_thread.start()

        _js_wait = float(os.environ.get("JOINT_STATES_WAIT_SEC", "30"))
        print(f"[INFO] Gazebo joint_states 대기 중 (최대 {_js_wait:.0f}s)...")
        if not ros.wait_for_joint_states(timeout=_js_wait):
            print("[ERROR] joint_states 수신 실패. Gazebo 실행·compose network_mode: service:gazebo 확인.")
            rclpy.shutdown()
            sys.exit(1)
        print("[INFO] joint_states 수신 완료.")
    else:
        print("[INFO] --no-ros 모드: Gazebo 없이 FK 시뮬레이션으로 학습합니다.")

    # PLACE: VecNormalize 등이 ``reset()`` 을 호출하기 **전에** 팔을 G1으로 맞춤.
    # (그렇지 않으면 IK 폴백 HOME → ``episode_reset(joint_target=HOME)`` 후 부트스트랩으로 G1,
    #  즉 홈→목표 두 번 궤적이 실제로 발생할 수 있음.)
    if not args.no_ros and resolved_stage == "PLACE":
        fk_place = RobotReachEnv(ros=None, seed=seed, **_stage_env_kwargs("PLACE"))
        q_g1 = fk_place._demo7_place_start_q()
        print("[INFO] PLACE: G1 시작 자세로 부트스트랩 (VecEnv/VecNormalize 초기화 전)")
        _ok = ros.bootstrap_rb3_to_q(q_g1)
        if not _ok:
            print("[WARN] PLACE 부트스트랩 타임아웃 — 이후 reset에서 궤적으로 보정됩니다.")

    # ── 환경 구성 ─────────────────────────────────────────────────
    eval_ros = None if (args.eval_no_ros and not args.no_ros) else ros
    if args.eval_no_ros and not args.no_ros:
        print("[INFO] 평가 env: FK 전용 (Gazebo 없음) → 빠른 평가")

    print(f"[INFO] 테이블 Reach 환경: stage={resolved_stage}, obs=29D, action=6D Δq")
    train_env = DummyVecEnv([make_env(ros,      resolved_stage, seed)])
    eval_env  = DummyVecEnv([make_env(eval_ros, resolved_stage, seed + 10_000)])
    train_env = VecMonitor(train_env)
    eval_env  = VecMonitor(eval_env)

    # ── VecNormalize ──────────────────────────────────────────────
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
        if args.algo == "sac":
            # SAC: obs=29D, action=6D
            # target_entropy=-3.0 (action_dim=6 → -dim/2=-3)
            # buffer_size=500k: off-policy 다양한 경험 보존
            model = SAC(
                policy="MlpPolicy",
                env=train_env,
                verbose=1,
                tensorboard_log=tb_path,
                seed=seed,
            learning_rate=3e-4,
            buffer_size=500_000,
            batch_size=256,
            tau=0.005,
            gamma=0.99,
            train_freq=1,
            gradient_steps=2,
            learning_starts=8_000,   # ↑ (3k→8k): 더 많은 랜덤 경험 쌓은 뒤 학습 시작
            ent_coef="auto",
            target_entropy=-1.5,     # ↑ (-3→-1.5): 엔트로피 높여 더 적극적으로 탐색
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
    print(f"[INFO] Stage : {resolved_stage}, algo={args.algo}")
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

        # ROS2 정리 (스핀 스레드가 살아 있을 때 먼저 shutdown 하면 RCLError 남)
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
