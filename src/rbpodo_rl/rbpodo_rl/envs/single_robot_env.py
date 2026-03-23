"""
single_robot_env.py — rb3_730es_u Gazebo + ROS2 강화학습 환경

Observation  22D : q(6) + e_pos(3) + e_ori(3) + topk_d(5) + topk_idx_norm(5)  [7점 링크 기반]
Action        6D : Δq, [-1,1]. dq[:3]=a[:3]*dq_max_pos, dq[3:]=a[3:]*dq_max_ori
Reward            : progress + success_bonus - collision - ground_contact (action_l2=0 단순화)
Curriculum        : 위치반경 / 자세각도 / 손목(wrist) / 성공률 자동전환
"""

from __future__ import annotations

import time
from collections import deque
from typing import Any

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from .robot_fk_rb3 import (
    fk_full,
    link_collision_points,
    link_surface_distance_matrix,
    topk_surface_distances,
    orientation_error_rotvec,
)
from .ros2_interface import ROS2Interface, JOINT_LIMITS

_TWO_PI = 2.0 * np.pi


def _axis_angle_to_R(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues 공식: (unit_axis, angle[rad]) → 3×3 회전행렬."""
    a = np.asarray(axis, dtype=float)
    n = np.linalg.norm(a)
    if n < 1e-12:
        return np.eye(3)
    a /= n
    K = np.array([[0., -a[2], a[1]], [a[2], 0., -a[0]], [-a[1], a[0], 0.]])
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


class RobotReachEnv(gym.Env):
    """
    rb3_730es_u 단일 로봇 Gazebo RL 환경.
    ros=None 이면 ROS2 없이 FK 시뮬레이션만으로 동작.
    """

    metadata = {"render_modes": ["human"], "render_fps": 30}

    # rb3 작업공간 상수 (goal sampling)
    _WS_Z   = (0.10, 0.80)
    _WS_R   = (0.20, 0.55)   # r_lo 0.20: 중심 근처 목표 제외 (3-DOF처럼 외곽 위주)
    _AXIS_EXCLUDE = 0.12  # 로봇 서 있는 수직축(xy 원점)으로부터 최소 거리

    def __init__(
        self,
        ros: ROS2Interface | None = None,
        *,
        # 스텝 제어
        step_sleep: float = 0.15,
        dq_max_pos: float = np.deg2rad(5.0),
        dq_max_ori: float = np.deg2rad(5.0),
        ddq_max_pos: float = np.deg2rad(6.0),
        ddq_max_ori: float = np.deg2rad(6.0),
        dq_max_pos_scale_3dof: tuple[float, float, float] | None = None,  # (base, shoulder, elbow) 스케일, None=동일
        # 셀프 충돌 (캡슐 모델: 반경은 LINK_RADII, 아래 파라미터는 backward-compat no-op)
        neighbor_exclusion: int | None = None,  # unused (캡슐 모델에서 불필요)
        thickness_margin: float = 0.02,          # unused (반경은 LINK_RADII에 내장)
        safe_margin: float = 0.03,
        # 성공 허용 오차
        tol_pos: float = 0.05,
        tol_ori: float = np.deg2rad(10.0),
        tol_gate: float = 0.08,
        # 에피소드
        max_steps: int = 250,
        topk: int = 5,
        # 위치 보상
        progress_weight_pos: float = 7.0,
        success_bonus_pos: float = 22.0,  # 15→22: 성공 신호 강화 (collision/ground_contact보다 우선)
        pos_abs_weight: float = 0.0,  # 단순화: P 단계는 progress/success 위주
        # 자세 보상
        progress_weight_ori: float = 2.5,
        success_bonus_ori: float = 12.0,
        pos_hold_weight: float = 2.0,
        pos_success_bonus_in_O: float = 0.0,
        # 안전
        collision_penalty: float = 10.0,
        ground_contact_penalty: float = 8.0,  # 바닥 접촉 시 패널티 (목표 도달 선호)
        safety_weight: float = 0.5,
        # 액션 정규화
        action_smoothing_weight: float = 0.0,
        action_l2_weight: float = 0.0,  # 단순화: 논문 방식에 맞춰 제거
        # 시간 패널티
        time_penalty_weight: float = 0.0,
        # 자세 편향
        z_floor: float = 0.08,  # 0.12→0.08: 낮은 목표 도달 허용
        ground_z_threshold: float = 0.05,  # 땅 접촉 판정용 (팔 z_min < 이 값이면 ground_contact)
        terminate_on_ground_contact: bool = True,  # True=바닥 접촉 시 종료, False=패널티만 (학습용)
        z_low_min_weight: float = 0.0,
        z_low_mean_weight: float = 0.0,
        spread_target: float = 0.22,
        spread_weight: float = 0.0,
        perp_weight: float = 0.0,   # P 모드에서 방향 편향 억제 (목표 도달과 충돌 방지)
        back_weight: float = 0.0,
        goal_xy_min_norm: float = 0.05,
        # 위치 커리큘럼
        curriculum_r_start: float = 0.12,  # tol_pos(0.05)보다 충분히 크게 시작해 가짜 성공 방지
        curriculum_r_end: float = 0.50,
        curriculum_episodes: int = 10000,
        curriculum_r_min: float = 0.10,  # goal이 성공 반경 안에서 생성되지 않도록 최소 반경 유지
        goal_sample_max_tries: int = 50,
        # 초반 고정 목표 커리큘럼: 처음 N 에피소드는 동일한 목표 사용, 이후 랜덤 전환
        goal_fixed_episodes: int = 0,  # 0: randomize_start 시 고정목표가 도달불가 → 커리큘럼만 사용
        # 성공률 기반 목표 전환 (P1 전용): sr >= threshold면 새 목표 랜덤 생성, sr 리셋
        goal_sr_threshold: float = 0.0,   # 0=비활성. 0.95면 sr>=0.95 시 목표 전환
        goal_sr_recent_window: int = 50,  # 최근 N 에피소드 성공률
        goal_sr_min_episodes: int = 20,   # 최소 N 에피소드 후에만 전환
        # 자세 커리큘럼
        ori_angle_start: float = np.deg2rad(0.0),
        ori_angle_end: float = np.deg2rad(60.0),
        ori_curriculum_episodes: int = 1800,
        # Stage1 손목 커리큘럼 (total_steps 기준)
        stage1_wrist_fixed_steps: int = 200_000,
        stage1_wrist_ramp_steps: int = 200_000,
        stage1_wrist_amp_start: float = 0.0,
        stage1_wrist_amp_end: float = np.deg2rad(60.0),
        # 성공률 커리큘럼
        sr_window: int = 100,
        sr_pos_advance_thresh: float = 0.60,
        sr_ori_advance_thresh: float = 0.50,
        sr_min_episodes_for_advance: int = 50,  # 이 수 이상 에피소드 후에만 전환 (초기 1~2ep로 전환 방지)
        auto_advance_mode: bool = False,
        # 랜덤 초기 자세
        randomize_start: bool = False,
        q0_sample_max_tries: int = 200,
        q0_safe_threshold: float | None = None,
        q0_move_duration: float = 2.5,
        # 도메인 랜덤화
        obs_noise_std: float = 0.0,
        # 보상 모드
        reward_mode: str = "P",
        # HER (GoalEnv) 모드
        use_her: bool = False,
        render_mode: str | None = None,
        seed: int | None = None,
    ):
        super().__init__()

        if reward_mode not in ("P", "O", "FT"):
            raise ValueError('reward_mode must be "P", "O", or "FT"')

        self.ros         = ros
        self.reward_mode = reward_mode
        self.use_her     = bool(use_her)

        # 모션
        self.step_sleep  = float(step_sleep)
        self.dq_max_pos  = float(dq_max_pos);  self.dq_max_ori  = float(dq_max_ori)
        self.ddq_max_pos = float(ddq_max_pos); self.ddq_max_ori = float(ddq_max_ori)
        self._dq_scale_3dof = (
            np.array(dq_max_pos_scale_3dof, dtype=np.float32)
            if dq_max_pos_scale_3dof is not None
            else np.ones(3, dtype=np.float32)
        )

        # capsule model: neighbor_exclusion / thickness_margin은 더 이상 사용 안 함 (backward-compat 보존)
        self.neighbor_exclusion = int(neighbor_exclusion) if neighbor_exclusion is not None else 1
        self.thickness_margin   = float(thickness_margin)
        self.safe_margin        = float(safe_margin)

        # 허용 오차
        self.tol_pos  = float(tol_pos)
        self.tol_ori  = float(tol_ori)
        self.tol_gate = float(tol_gate)

        # 에피소드
        self.max_steps = int(max_steps)
        self.topk      = int(topk)

        # 보상 가중치
        self.progress_weight_pos    = float(progress_weight_pos)
        self.success_bonus_pos      = float(success_bonus_pos)
        self.pos_abs_weight         = float(pos_abs_weight)
        self.progress_weight_ori    = float(progress_weight_ori)
        self.success_bonus_ori      = float(success_bonus_ori)
        self.pos_hold_weight        = float(pos_hold_weight)
        self.pos_success_bonus_in_O = float(pos_success_bonus_in_O)
        self.collision_penalty       = float(collision_penalty)
        self.ground_contact_penalty  = float(ground_contact_penalty)
        self.safety_weight           = float(safety_weight)
        self.action_smoothing_weight= float(action_smoothing_weight)
        self.action_l2_weight       = float(action_l2_weight)
        self.time_penalty_weight    = float(time_penalty_weight)

        # 자세 편향
        self.z_floor           = float(z_floor)
        self.ground_z_threshold = float(ground_z_threshold)
        self.terminate_on_ground_contact = bool(terminate_on_ground_contact)
        self.z_low_min_weight  = float(z_low_min_weight)
        self.z_low_mean_weight = float(z_low_mean_weight)
        self.spread_target     = float(spread_target)
        self.spread_weight     = float(spread_weight)
        self.perp_weight       = float(perp_weight)
        self.back_weight       = float(back_weight)
        self.goal_xy_min_norm  = float(goal_xy_min_norm)

        # 커리큘럼
        self.curriculum_r_start    = float(curriculum_r_start)
        self.curriculum_r_end      = float(curriculum_r_end)
        self.curriculum_r_min      = float(curriculum_r_min)
        self.curriculum_episodes   = int(curriculum_episodes)
        self.goal_sample_max_tries = int(goal_sample_max_tries)
        self.goal_fixed_episodes   = int(goal_fixed_episodes)
        self.goal_sr_threshold     = float(goal_sr_threshold)
        self.goal_sr_recent_window = int(goal_sr_recent_window)
        self.goal_sr_min_episodes  = int(goal_sr_min_episodes)
        self._fixed_goal_cache: np.ndarray | None = None
        self._sr_recent: deque = deque(maxlen=max(50, int(goal_sr_recent_window)))  # goal 전환용
        self.ori_angle_start          = float(ori_angle_start)
        self.ori_angle_end            = float(ori_angle_end)
        self.ori_curriculum_episodes  = int(ori_curriculum_episodes)
        self.stage1_wrist_fixed_steps = int(stage1_wrist_fixed_steps)
        self.stage1_wrist_ramp_steps  = int(stage1_wrist_ramp_steps)
        self.stage1_wrist_amp_start   = float(stage1_wrist_amp_start)
        self.stage1_wrist_amp_end     = float(stage1_wrist_amp_end)

        # 성공률
        self.sr_window                 = int(sr_window)
        self.sr_pos_advance_thresh     = float(sr_pos_advance_thresh)
        self.sr_ori_advance_thresh    = float(sr_ori_advance_thresh)
        self.sr_min_episodes_for_advance = int(sr_min_episodes_for_advance)
        self.auto_advance_mode         = bool(auto_advance_mode)

        # 랜덤 초기 자세
        self.randomize_start     = bool(randomize_start)
        self.q0_sample_max_tries = int(q0_sample_max_tries)
        self.q0_safe_threshold   = float(safe_margin if q0_safe_threshold is None
                                         else q0_safe_threshold)
        self.q0_move_duration    = float(q0_move_duration)

        # 도메인 랜덤화
        self.obs_noise_std = float(obs_noise_std)

        # Gym spaces
        self.joint_limits = np.asarray(JOINT_LIMITS, dtype=np.float32)
        obs_dim = 6 + 3 + 3 + self.topk + self.topk
        self.action_space = spaces.Box(-1.0, 1.0, shape=(6,), dtype=np.float32)
        if self.use_her:
            # HER: Dict(observation 22D, achieved_goal 3D, desired_goal 3D)
            self.observation_space = spaces.Dict({
                "observation": spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32),
                "achieved_goal": spaces.Box(-np.inf, np.inf, shape=(3,), dtype=np.float32),
                "desired_goal": spaces.Box(-np.inf, np.inf, shape=(3,), dtype=np.float32),
            })
        else:
            self.observation_space = spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)

        # 학습 카운터
        self.np_random     = None
        self._seed         = seed
        self.episode_count = 0
        self.steps         = 0
        self.total_steps   = 0

        # 에피소드 상태
        self.q      = np.zeros(6, dtype=np.float32)
        self.p_goal = np.zeros(3, dtype=np.float32)
        self.R_goal = np.eye(3, dtype=np.float32)

        self.pos_bonus_given       = False
        self.ori_bonus_given       = False
        self.pos_reached_once      = False
        self._pos_bonus_in_O_given = False

        self.a_prev   = np.zeros(6, dtype=np.float32)
        self._dq_prev = np.zeros(6, dtype=np.float32)
        self._cache: dict[str, Any] = {}

        self._wrist_mode = "none"
        self._wrist_amp  = 0.0

        self._sr_pos_buf  = deque(maxlen=self.sr_window)
        self._sr_pose_buf = deque(maxlen=self.sr_window)

        # 목표 마커 스폰 (Gazebo 연결 시 1회, 로봇 수직축에서 12cm 이상 떨어진 위치)
        if self.ros is not None:
            r = np.random.uniform(max(self._WS_R[0], self._AXIS_EXCLUDE), self._WS_R[1])
            th = np.random.uniform(0, _TWO_PI)
            z = np.random.uniform(self._WS_Z[0], self._WS_Z[1])
            x, y = r * np.cos(th), r * np.sin(th)
            self.ros.spawn_goal_marker(x, y, z)

    # ── 외부 API ──────────────────────────────────────────────────

    def set_ros(self, ros: ROS2Interface)        : self.ros = ros

    def set_reward_mode(self, mode: str):
        if mode not in ("P", "O", "FT"):
            raise ValueError('mode must be "P", "O", or "FT"')
        self.reward_mode = mode

    def set_tolerances(
        self,
        tol_pos: float | None = None,
        tol_ori: float | None = None,
    ):
        if tol_pos is not None: self.tol_pos = float(tol_pos)
        if tol_ori is not None: self.tol_ori = float(tol_ori)

    # ── 성공률 ────────────────────────────────────────────────────

    @staticmethod
    def _buf_rate(buf: deque) -> float:
        return sum(buf) / len(buf) if buf else 0.0

    def get_success_rate_pos(self)  -> float: return self._buf_rate(self._sr_pos_buf)
    def get_success_rate_pose(self) -> float: return self._buf_rate(self._sr_pose_buf)

    # ── 커리큘럼 ─────────────────────────────────────────────────

    def _curriculum_t(self, episodes: int) -> float:
        return min(self.episode_count / episodes, 1.0) if episodes > 0 else 1.0

    def _curriculum_radius(self) -> float:
        t = self._curriculum_t(self.curriculum_episodes)
        return (1.0 - t) * self.curriculum_r_start + t * self.curriculum_r_end

    def _curriculum_ori_angle(self) -> float:
        t = self._curriculum_t(self.ori_curriculum_episodes)
        return (1.0 - t) * self.ori_angle_start + t * self.ori_angle_end

    def _ori_reward_weight(self) -> float:
        """자세 보상 가중치: 커리큘럼 진행도 0→1 (초반 약하게)."""
        return self._curriculum_t(self.ori_curriculum_episodes)

    def _stage1_wrist_schedule(self) -> tuple[str, float]:
        """단순화된 stage1: P는 wrist 고정, O/FT에서만 wrist 사용."""
        if self.reward_mode == "P":
            return "fixed0", 0.0
        return "none", 0.0

    def _maybe_auto_advance(self):
        """성공률 임계값 달성 시 reward_mode 자동 전환."""
        if not self.auto_advance_mode:
            return
        if self.episode_count < self.sr_min_episodes_for_advance:
            return
        if self.reward_mode == "P":
            sr = self.get_success_rate_pos()
            if sr >= self.sr_pos_advance_thresh:
                self.set_reward_mode("O")
                print(f"[AutoAdvance] P→O  (ep={self.episode_count}, sr_pos={sr:.2f})")
        elif self.reward_mode == "O":
            sr = self.get_success_rate_pose()
            if sr >= self.sr_ori_advance_thresh:
                self.set_reward_mode("FT")
                print(f"[AutoAdvance] O→FT (ep={self.episode_count}, sr_pose={sr:.2f})")

    # ── q0 안전 샘플 ─────────────────────────────────────────────

    def _compute_d_eff_only(self, q: np.ndarray) -> float:
        """q 한 개의 d_eff (캡슐 표면 거리 최솟값, q0 안전 판정용)."""
        _, joints, _, _ = fk_full(q)
        pts, radii = link_collision_points(joints)
        D_surf = link_surface_distance_matrix(pts, radii)
        return float(np.nanmin(D_surf))

    def _sample_q0_safe_with_wrist(
        self, wrist_mode: str, amp: float
    ) -> tuple[np.ndarray, float, bool]:
        """
        충돌 없는 안전한 초기 자세 q0 샘플.
        Returns: (q0, d_eff, threshold_met)
        """
        lo, hi = self.joint_limits[:, 0], self.joint_limits[:, 1]
        best_q, best_d = np.zeros(6, dtype=np.float32), -np.inf

        for _ in range(self.q0_sample_max_tries):
            q = np.empty(6, dtype=np.float32)
            q[:3] = self.np_random.uniform(lo[:3], hi[:3])
            if wrist_mode == "fixed0":
                q[3:] = 0.0
            elif wrist_mode in ("ramp", "full"):
                q[3:] = self.np_random.uniform(-amp, amp, size=3)
            else:
                q[3:] = self.np_random.uniform(lo[3:], hi[3:])

            q = self._clip_q(q)
            d = self._compute_d_eff_only(q)
            if d > best_d:
                best_d, best_q = d, q.copy()
            if d > self.q0_safe_threshold:
                return best_q, best_d, True

        return best_q, best_d, False

    # ── 목표 샘플 ────────────────────────────────────────────────

    def _clip_q(self, q: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(q, dtype=np.float32),
                       self.joint_limits[:, 0], self.joint_limits[:, 1])

    def _sample_fixed_goal_init(self, p_end: np.ndarray) -> np.ndarray:
        """초반 고정 목표: 시작 위치(p_end) 근처에서 샘플 → 초기 성공 경험 유도.

        홈에서 시작 시 목표가 멀면 성공 불가 → '충돌만 피하기'에 갇힘.
        p_end + 작은 오프셋(0.06~0.12m)으로 목표를 두어, 초기에 성공 경험을 쌓을 수 있게 함.
        """
        r_lo = max(self.curriculum_r_min, self.tol_pos + 0.01)  # tol_pos보다 약간 멀게
        r_hi = min(self.curriculum_r_start * 2.0, 0.15)        # 가깝지만 도달 가능
        for _ in range(self.goal_sample_max_tries):
            v = self.np_random.normal(size=3)
            n = np.linalg.norm(v)
            if n < 1e-9:
                continue
            g = p_end + (v / n * self.np_random.uniform(r_lo, r_hi)).astype(np.float32)
            hd = np.linalg.norm(g[:2])
            if (self._WS_R[0] <= hd <= self._WS_R[1]
                    and self._WS_Z[0] <= g[2] <= self._WS_Z[1]
                    and hd >= self._AXIS_EXCLUDE):
                return g
        return p_end + np.array([0.08, 0.0, 0.0], dtype=np.float32)

    def _sample_goal_curriculum_random(self, p_end: np.ndarray) -> np.ndarray:
        """커리큘럼 반경 내 랜덤 목표 (goal_sr 전환 시 새 목표용)."""
        z_lo, z_hi = self._WS_Z
        r_lo, r_hi = self._WS_R
        r_max = self._curriculum_radius()
        r_min = min(max(self.curriculum_r_min, self.tol_pos * 1.5), max(r_max - 1e-6, 0.0))
        for _ in range(self.goal_sample_max_tries):
            v = self.np_random.normal(size=3)
            n = np.linalg.norm(v)
            if n < 1e-9:
                continue
            g = p_end + (v / n * self.np_random.uniform(r_min, r_max)).astype(np.float32)
            hd = np.linalg.norm(g[:2])
            if r_lo <= hd <= r_hi and z_lo <= g[2] <= z_hi and hd >= self._AXIS_EXCLUDE:
                return g.astype(np.float32)
        r_fb = min(r_max * 2.0, 0.25)
        for _ in range(self.goal_sample_max_tries):
            v = self.np_random.normal(size=3)
            n = np.linalg.norm(v)
            if n < 1e-9:
                continue
            g = p_end + (v / n * self.np_random.uniform(r_max, r_fb)).astype(np.float32)
            hd = np.linalg.norm(g[:2])
            if r_lo <= hd <= r_hi and z_lo <= g[2] <= z_hi and hd >= self._AXIS_EXCLUDE:
                return g.astype(np.float32)
        theta = self.np_random.uniform(0.0, _TWO_PI)
        hr = self.np_random.uniform(max(r_lo, self._AXIS_EXCLUDE), r_hi)
        return np.array([hr * np.cos(theta), hr * np.sin(theta),
                        self.np_random.uniform(z_lo, z_hi)], dtype=np.float32)

    def _sample_goal_position(self, p_end: np.ndarray) -> np.ndarray:
        """커리큘럼 반경 + rb3 작업공간 조건 만족하는 목표 위치.

        - goal_sr_threshold > 0: 성공률 >= threshold면 새 목표 랜덤 생성, sr 리셋 (P1 전용)
        - goal_fixed_episodes > 0: 처음 N 에피소드 고정 목표
        - 그 외: 커리큘럼 랜덤 목표
        """
        # ── 성공률 기반 목표 전환 (P1: sr>=0.95 시 새 목표) ─────────────────
        if self.goal_sr_threshold > 0:
            n = len(self._sr_recent)
            if n >= self.goal_sr_min_episodes:
                sr = sum(self._sr_recent) / n
                if sr >= self.goal_sr_threshold:
                    # 새 목표 랜덤 생성, sr 리셋
                    self._fixed_goal_cache = self._sample_goal_curriculum_random(p_end)
                    self._sr_recent.clear()
                    print(f"[P1 goal] sr={sr:.2f} >= {self.goal_sr_threshold} → 새 목표 전환")
                    return self._fixed_goal_cache.copy()
            # 고정 목표 유지 (또는 최초 1회 샘플)
            if self._fixed_goal_cache is None:
                self._fixed_goal_cache = self._sample_fixed_goal_init(p_end)
            return self._fixed_goal_cache.copy()

        # ── 초반 고정 목표 구간 ──────────────────────────────────────
        if self.goal_fixed_episodes > 0 and self.episode_count < self.goal_fixed_episodes:
            if self._fixed_goal_cache is None:
                self._fixed_goal_cache = self._sample_fixed_goal_init(p_end)
            return self._fixed_goal_cache.copy()

        # ── 커리큘럼 랜덤 목표 구간 ─────────────────────────────────
        z_lo, z_hi = self._WS_Z
        r_lo, r_hi = self._WS_R
        r_max = self._curriculum_radius()
        # goal이 tol_pos 근처/내부에서 생성되면 "가만히 있기"가 유리해지므로 최소 반경을 둔다.
        r_min = min(max(self.curriculum_r_min, self.tol_pos * 1.5), max(r_max - 1e-6, 0.0))

        for _ in range(self.goal_sample_max_tries):
            v = self.np_random.normal(size=3)
            n = np.linalg.norm(v)
            if n < 1e-9:
                continue
            g  = p_end + (v / n * self.np_random.uniform(r_min, r_max)).astype(np.float32)
            hd = np.linalg.norm(g[:2])
            if r_lo <= hd <= r_hi and z_lo <= g[2] <= z_hi and hd >= self._AXIS_EXCLUDE:
                return g.astype(np.float32)

        # fallback 1: r_max 확장(최대 0.25m)으로 p_end 근처에서 재시도 (멀리 떨어진 목표 방지)
        r_fb = min(r_max * 2.0, 0.25)
        for _ in range(self.goal_sample_max_tries):
            v = self.np_random.normal(size=3)
            n = np.linalg.norm(v)
            if n < 1e-9:
                continue
            g  = p_end + (v / n * self.np_random.uniform(r_max, r_fb)).astype(np.float32)
            hd = np.linalg.norm(g[:2])
            if r_lo <= hd <= r_hi and z_lo <= g[2] <= z_hi and hd >= self._AXIS_EXCLUDE:
                return g.astype(np.float32)

        # fallback 2: 작업공간에서 직접 샘플 (로봇 수직축 제외)
        for _ in range(self.goal_sample_max_tries):
            theta = self.np_random.uniform(0.0, _TWO_PI)
            hr    = self.np_random.uniform(max(r_lo, self._AXIS_EXCLUDE), r_hi)
            g     = np.array([hr * np.cos(theta), hr * np.sin(theta),
                             self.np_random.uniform(z_lo, z_hi)], dtype=np.float32)
            if np.linalg.norm(g[:2]) >= self._AXIS_EXCLUDE:
                return g
        hr = self.np_random.uniform(max(r_lo, self._AXIS_EXCLUDE), r_hi)
        theta = self.np_random.uniform(0.0, _TWO_PI)
        return np.array([hr * np.cos(theta), hr * np.sin(theta),
                         self.np_random.uniform(z_lo, z_hi)], dtype=np.float32)

    def _sample_goal_orientation(self) -> np.ndarray:
        """커리큘럼 최대 각도 범위 내 랜덤 R_goal (3×3)."""
        angle_max = self._curriculum_ori_angle()
        if angle_max <= 1e-9:
            return np.eye(3, dtype=np.float32)
        axis = self.np_random.normal(size=3)
        n    = np.linalg.norm(axis)
        axis = axis / n if n > 1e-9 else np.array([1., 0., 0.])
        return _axis_angle_to_R(axis, self.np_random.uniform(0.0, angle_max)).astype(np.float32)

    # ── FK → obs 계산 ─────────────────────────────────────────────

    def _compute_all(self) -> np.ndarray:
        """self.q → FK → obs(22D) 계산 + _cache 저장."""
        T07, joints, _, poly = fk_full(self.q)
        p_end = T07[:3, 3].astype(np.float32)
        R_end = T07[:3, :3].astype(np.float32)

        e_pos = (self.p_goal - p_end).astype(np.float32)
        e_ori, ori_err = orientation_error_rotvec(R_end, self.R_goal)

        # 캡슐 기반 자기충돌: URDF 반경 내장, 표면 거리 계산
        pts, radii = link_collision_points(joints)
        D_surf = link_surface_distance_matrix(pts, radii)
        d_eff  = float(np.nanmin(D_surf))
        topk_d, topk_norm = topk_surface_distances(D_surf, k=self.topk)

        # P 단계는 orientation을 관측에서 제거해 reaching에만 집중
        e_ori_obs = np.zeros(3, dtype=np.float32) if self.reward_mode == "P" else e_ori.astype(np.float32)
        obs = np.concatenate([
            self.q, e_pos, e_ori_obs,
            topk_d, topk_norm,
        ]).astype(np.float32)

        if self.obs_noise_std > 0.0:
            obs += self.np_random.normal(0, self.obs_noise_std, size=obs.shape).astype(np.float32)

        self._cache = dict(
            p_end=p_end, R_end=R_end,
            e_pos=e_pos, e_ori=e_ori.astype(np.float32), ori_err=float(ori_err),
            pts=pts, D_surf=D_surf, d_eff=d_eff,
            topk_d=topk_d,
        )
        return obs

    def _obs_to_her_dict(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        """22D obs → HER Dict(observation, achieved_goal, desired_goal)."""
        observation = obs.astype(np.float32)
        return {
            "observation": observation,
            "achieved_goal": self._cache["p_end"].astype(np.float32),
            "desired_goal": self.p_goal.astype(np.float32),
        }

    def compute_reward(self, achieved_goal: np.ndarray, desired_goal: np.ndarray, info: dict | None) -> np.ndarray:
        """
        HER용 sparse reward. vectorized.
        achieved_goal, desired_goal: (n, 3)
        returns: (n,) 0 if ||achieved - desired|| <= tol else -1
        """
        achieved_goal = np.asarray(achieved_goal, dtype=np.float32)
        desired_goal = np.asarray(desired_goal, dtype=np.float32)
        if achieved_goal.ndim == 1:
            achieved_goal = achieved_goal.reshape(1, -1)
        if desired_goal.ndim == 1:
            desired_goal = desired_goal.reshape(1, -1)
        d = np.linalg.norm(achieved_goal - desired_goal, axis=-1)
        return np.where(d <= self.tol_pos, 0.0, -1.0).astype(np.float32)

    # ── 보상 구성요소 ─────────────────────────────────────────────

    def _r_safety(self) -> float:
        # 논문 공식: r_self = -k * max(0, d_safe - d_self)
        # d <= 0 (실제 충돌): hard termination penalty
        # 0 < d < safe_margin: 거리 부족에 비례하는 연속 페널티
        # d >= safe_margin: 0
        d = self._cache["d_eff"]
        if d <= 0.0:
            return -self.collision_penalty
        return -self.safety_weight * max(0.0, self.safe_margin - d)

    def _r_posture(self) -> tuple[float, dict]:
        """진단용 posture metric만 계산하고 기본 reward에는 넣지 않는다."""
        pts = self._cache["pts"]   # (7,3) 캡슐 대표점
        z   = pts[:, 2]

        # Z 낮음
        z_min    = float(np.min(z))
        viol_min = max(0.0, self.z_floor - z_min)
        viol_mean= float(np.mean(np.maximum(0.0, self.z_floor - z)))
        r_z      = -(self.z_low_min_weight * viol_min + self.z_low_mean_weight * viol_mean)

        # Spread
        v      = pts[:, :2]
        spread = float(np.mean(np.linalg.norm(v - np.mean(v, axis=0), axis=1)))
        r_spread = -self.spread_weight * max(0.0, spread - self.spread_target)

        # 방향
        goal_xy   = self.p_goal[:2]
        g_norm    = float(np.linalg.norm(goal_xy))
        perp_mean = back_mean = r_dir = 0.0
        if g_norm >= self.goal_xy_min_norm:
            u         = goal_xy / g_norm
            proj      = v @ u
            perp_mean = float(np.mean(np.linalg.norm(v - proj[:, None] * u, axis=1)))
            back_mean = float(np.mean(np.maximum(0.0, -proj)))
            r_dir     = -(self.perp_weight * perp_mean + self.back_weight * back_mean)

        return 0.0, dict(
            z_min=z_min, viol_z_min=viol_min, viol_z_mean=viol_mean, r_z=r_z,
            spread=spread, r_spread=r_spread,
            perp_mean=perp_mean, back_mean=back_mean, r_dir=r_dir,
        )

    def _compute_reward(
        self,
        prev_e_pos: float, prev_e_ori: float,
        e_pos_norm: float, e_ori_norm: float,
        success_pos: bool, success_ori: bool,
        common: float,
    ) -> tuple[float, dict]:
        """보상 모든 항목 계산. side effect: pos/ori 보너스 플래그 갱신."""
        gate  = e_pos_norm <= self.tol_gate
        ori_w = self._ori_reward_weight()

        # 위치 진척: 가까워질 때만 보상, 멀어질 때는 0 (패널티 없음)
        # → 반대 방향 이동 패널티 제거로 '가만히 있기' 위험 회피 학습 방지
        progress_pos   = prev_e_pos - e_pos_norm
        r_pos_progress = self.progress_weight_pos * max(0.0, progress_pos)
        # 거리 기반 절대 보상: 매 스텝 현재 거리에 비례한 패널티 → 가만히 있으면 불리
        r_pos_abs      = -self.pos_abs_weight * e_pos_norm
        # 시간 패널티: 매 스텝 작은 패널티 → 빠른 목표 도달 유도
        r_time         = -self.time_penalty_weight
        r_pos_success  = 0.0
        if not self.pos_bonus_given and success_pos:
            self.pos_bonus_given  = True
            self.pos_reached_once = True
            r_pos_success = self.success_bonus_pos

        # 자세 진척 (gate 이후 + ori_w)
        progress_ori   = prev_e_ori - e_ori_norm
        r_ori_progress = ori_w * self.progress_weight_ori * progress_ori if gate else 0.0
        r_ori_success  = 0.0
        if gate and not self.ori_bonus_given and success_ori:
            self.ori_bonus_given = True
            r_ori_success = ori_w * self.success_bonus_ori

        # 모드별
        r_pos_hold = 0.0
        if self.reward_mode in ("O", "FT"):
            r_pos_hold = -self.pos_hold_weight * max(0.0, e_pos_norm - self.tol_gate)

        r_pos_in_O = 0.0

        pos_lock = self.reward_mode == "FT" and self.pos_reached_once
        if pos_lock:
            r_pos_progress *= 0.25

        R_P  = r_pos_progress + r_pos_abs + r_time + r_pos_success + common
        R_O  = r_ori_progress + r_ori_success + r_pos_hold + common
        R_FT = r_pos_progress + r_pos_abs + r_time + r_pos_success + r_ori_progress + r_ori_success + r_pos_hold + common

        if self.reward_mode == "P":
            reward = R_P
        elif self.reward_mode == "O":
            reward = R_O
        else:
            reward = R_FT

        return float(np.clip(reward, -15.0, 15.0)), dict(
            gate=gate, ori_w=ori_w,
            R_P=R_P, R_O=R_O, R_FT=R_FT,
            progress_pos=progress_pos, r_pos_progress=r_pos_progress, r_pos_abs=r_pos_abs,
            r_time=r_time, r_pos_success=r_pos_success,
            progress_ori=progress_ori, r_ori_progress=r_ori_progress, r_ori_success=r_ori_success,
            r_pos_hold=r_pos_hold, r_pos_in_O=r_pos_in_O,
            pos_reached_once=self.pos_reached_once,
            pos_lock_active=pos_lock,
        )

    # ── 액션 처리 ────────────────────────────────────────────────

    def _process_action(self, action: np.ndarray) -> tuple[np.ndarray, float, float]:
        """action clip → velocity/acceleration 제한 → (dq, r_l2, r_smooth)."""
        a  = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        dq = np.empty(6, dtype=np.float32)
        dq[:3] = a[:3] * self.dq_max_pos * self._dq_scale_3dof
        dq[3:] = a[3:] * self.dq_max_ori

        # P/fixed0 단계는 실제로 wrist를 고정해야 3-DOF reaching을 먼저 학습할 수 있다.
        if self.reward_mode == "P" and self._wrist_mode == "fixed0":
            dq[3:] = 0.0
        elif self.reward_mode == "P" and self._wrist_mode == "ramp":
            dq[3:] = np.clip(dq[3:], -self._wrist_amp, self._wrist_amp)

        # acceleration hard limit
        if self.ddq_max_pos > 0:
            dq[:3] = self._dq_prev[:3] + np.clip(
                dq[:3] - self._dq_prev[:3], -self.ddq_max_pos, self.ddq_max_pos
            )
        if self.ddq_max_ori > 0:
            dq[3:] = self._dq_prev[3:] + np.clip(
                dq[3:] - self._dq_prev[3:], -self.ddq_max_ori, self.ddq_max_ori
            )

        # fixed0: 가속 제한이 dq[3:]를 덮어썼을 수 있음 → 최종적으로 wrist 0 강제
        if self.reward_mode == "P" and self._wrist_mode == "fixed0":
            dq[3:] = 0.0

        r_l2     = -self.action_l2_weight * float(np.dot(dq, dq))
        r_smooth = 0.0

        self.a_prev   = a
        self._dq_prev = dq.copy()
        return dq, r_l2, r_smooth

    def _execute_action(self, dq: np.ndarray):
        """dq 적용 → ROS2 전송 또는 시뮬 직접 갱신."""
        new_q = self._clip_q(self.q + dq)
        if self.reward_mode == "P" and self._wrist_mode == "fixed0":
            new_q[3:] = 0.0
        elif self.reward_mode == "P" and self._wrist_mode == "ramp":
            new_q[3:] = np.clip(new_q[3:], -self._wrist_amp, self._wrist_amp)
        if self.ros is not None:
            self.ros.send_joint_positions(new_q, duration_sec=self.step_sleep)
            time.sleep(self.step_sleep)
            self.q = self.ros.get_joint_pos()
        else:
            self.q = new_q

    # ── Gym API ──────────────────────────────────────────────────

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            super().reset(seed=seed)
            self.np_random = np.random.default_rng(seed)
        elif self.np_random is None:
            self.np_random = np.random.default_rng(self._seed)

        # 에피소드 플래그 초기화
        self.steps      = 0
        self.a_prev     = np.zeros(6, dtype=np.float32)
        self._dq_prev   = np.zeros(6, dtype=np.float32)
        self.pos_bonus_given = self.ori_bonus_given = self.pos_reached_once = False
        self._pos_bonus_in_O_given = False
        self.episode_count += 1

        # 손목 커리큘럼 스케줄
        self._wrist_mode, self._wrist_amp = self._stage1_wrist_schedule()

        # 초기 자세 설정: 항상 홈 복귀 후 필요시 q0로 이동
        if self.ros is not None:
            self.ros.episode_reset()

        if self.randomize_start:
            q0, _, _ = self._sample_q0_safe_with_wrist(self._wrist_mode, self._wrist_amp)
            if self.ros is not None:
                self.ros.send_joint_positions(q0, duration_sec=self.q0_move_duration)
                time.sleep(self.q0_move_duration + 0.3)
                self.q = self.ros.get_joint_pos()
            else:
                self.q = q0
        else:
            self.q = self.ros.get_joint_pos() if self.ros is not None \
                else np.zeros(6, dtype=np.float32)
            # 손목 커리큘럼 강제 적용
            if self._wrist_mode == "fixed0":
                self.q[3:] = 0.0
            elif self._wrist_mode in ("ramp", "full"):
                self.q[3:] = np.clip(self.q[3:], -self._wrist_amp, self._wrist_amp)

        # FK로 현재 TCP
        T07_0, _, _, _ = fk_full(self.q)
        p_end_start = T07_0[:3, 3].astype(np.float32)
        R_end_start = T07_0[:3, :3].astype(np.float32)

        # 목표 샘플
        self.p_goal = self._sample_goal_position(p_end_start)
        if self.reward_mode == "P":
            self.R_goal, ori_goal_mode = R_end_start.copy(), "R_goal=R_end_start (denoise)"
        else:
            self.R_goal, ori_goal_mode = self._sample_goal_orientation(), "sampled"

        # Gazebo 목표 마커 이동
        if self.ros is not None:
            self.ros.move_goal_marker(*self.p_goal.tolist())

        obs = self._compute_all()
        if self.use_her:
            obs = self._obs_to_her_dict(obs)
        info = {
            "p_goal": self.p_goal.copy(), "R_goal": self.R_goal.copy(),
            "p_end" : self._cache["p_end"].copy(),
            "e_pos_norm"               : float(np.linalg.norm(self._cache["e_pos"])),
            "e_ori_norm"               : float(self._cache["ori_err"]),
            "d_effective_min"          : self._cache["d_eff"],
            "curriculum_r_max"         : self._curriculum_radius(),
            "curriculum_ori_angle_max" : float(np.rad2deg(self._curriculum_ori_angle())),
            "ori_goal_mode"            : ori_goal_mode,
            "episode_count"            : self.episode_count,
            "total_steps"              : self.total_steps,
            "reward_mode"              : self.reward_mode,
            "wrist_mode"               : self._wrist_mode,
            "wrist_amp_rad"            : self._wrist_amp,
            "sr_pos"                   : self.get_success_rate_pos(),
            "sr_pose"                  : self.get_success_rate_pose(),
            "randomize_start"          : self.randomize_start,
            "goal_is_fixed"            : (self.goal_fixed_episodes > 0
                                          and self.episode_count < self.goal_fixed_episodes),
            "goal_sr_recent"           : (sum(self._sr_recent) / len(self._sr_recent)
                                          if self._sr_recent else 0.0),
        }
        return obs, info

    def step(self, action: np.ndarray):
        self.steps       += 1
        self.total_steps += 1

        # 1. action → dq, 페널티 계산
        dq, r_l2, r_smooth = self._process_action(action)
        prev_e_pos = float(np.linalg.norm(self._cache.get("e_pos", np.zeros(3))))
        prev_e_ori = float(self._cache.get("ori_err", 0.0))

        # 2. 관절 이동
        self._execute_action(dq)

        # 3. FK → obs
        obs = self._compute_all()
        e_pos_norm = float(np.linalg.norm(self._cache["e_pos"]))
        e_ori_norm = float(self._cache["ori_err"])
        d_eff      = float(self._cache["d_eff"])

        # 4. 종료 판정
        collision       = d_eff <= 0.0
        # 베이스(P0) 제외, pts[1:] = [P1_shoulder ~ P4_tcp] (6점)
        disc_arm        = self._cache["pts"][1:]
        z_min_arm       = float(np.min(disc_arm[:, 2]))
        ground_contact  = z_min_arm < self.ground_z_threshold
        success_pos     = e_pos_norm <= self.tol_pos
        success_ori     = e_ori_norm <= self.tol_ori
        success_pose    = success_pos and success_ori
        truncated       = self.steps >= self.max_steps
        terminated      = bool(
            collision
            or (ground_contact and self.terminate_on_ground_contact)
            or (success_pos if self.reward_mode == "P" else success_pose)
        )

        # 5. 보상
        r_safety              = self._r_safety()
        if ground_contact and not collision:
            r_safety -= self.ground_contact_penalty
        r_posture, posture_log = self._r_posture()
        common = r_safety + r_l2 + r_smooth + r_posture

        reward, reward_log = self._compute_reward(
            prev_e_pos, prev_e_ori, e_pos_norm, e_ori_norm,
            success_pos, success_ori, common,
        )

        # 6. 성공률 업데이트
        if terminated or truncated:
            self._sr_pos_buf.append(int(success_pos))
            self._sr_pose_buf.append(int(success_pose))
            if self.goal_sr_threshold > 0:
                self._sr_recent.append(int(success_pos))
            self._maybe_auto_advance()
            # Gazebo: 에피소드 종료 시 즉시 pause → 중력으로 바닥 낙하 방지
            if self.ros is not None:
                self.ros.pause_physics()

        # 7. info (termination_cause: collision/success/truncated 진단용)
        term_cause = "collision" if collision else ("success" if (terminated and success_pos) else ("truncated" if truncated else "step"))
        info = {
            "p_goal": self.p_goal.copy(), "R_goal": self.R_goal.copy(),
            "p_end" : self._cache["p_end"].copy(),
            "e_pos_norm": e_pos_norm, "e_ori_norm": e_ori_norm,
            "d_effective_min": d_eff, "collision": collision,
            "ground_contact": ground_contact, "z_min_arm": z_min_arm,
            "success_pos": success_pos, "success_ori": success_ori, "success_pose": success_pose,
            "termination_cause": term_cause,
            "reward_mode": self.reward_mode, "reward_used": reward,
            "r_safety": r_safety, "r_l2": r_l2, "r_smooth": r_smooth,
            "r_posture": r_posture,
            **reward_log, **posture_log,
            "steps": self.steps, "total_steps": self.total_steps,
            "truncated": truncated, "terminated": terminated,
            "wrist_mode": self._wrist_mode, "wrist_amp_rad": self._wrist_amp,
            "curriculum_r_max": self._curriculum_radius(),
            "curriculum_ori_deg": float(np.rad2deg(self._curriculum_ori_angle())),
            "episode_count": self.episode_count,
            "sr_pos": self.get_success_rate_pos(), "sr_pose": self.get_success_rate_pose(),
        }
        if self.use_her:
            obs = self._obs_to_her_dict(obs)
        return obs, reward, terminated, truncated, info

    def render(self):
        pass


# ── 동작 확인 (Gazebo 없이) ───────────────────────────────────────

if __name__ == "__main__":
    env = RobotReachEnv(
        ros=None,
        reward_mode="P",
        seed=0,
        stage1_wrist_fixed_steps=200_000,
        auto_advance_mode=True,
        sr_pos_advance_thresh=0.6,
        randomize_start=True,
        q0_sample_max_tries=200,
    )

    obs, info = env.reset()
    print(f"obs  : {obs.shape}  wrist={info['wrist_mode']}  ori_goal={info['ori_goal_mode']}")
    print(f"e_pos={info['e_pos_norm']:.4f}  d_eff={info['d_effective_min']:.4f}")

    ep_r = 0.0
    for t in range(50):
        obs, r, term, trunc, info = env.step(
            np.random.uniform(-0.3, 0.3, size=6).astype(np.float32)
        )
        ep_r += r
        if t < 3 or term or trunc:
            print(f"[{t:3d}] r={r:+.3f}  e_pos={info['e_pos_norm']:.4f}"
                  f"  e_ori={np.rad2deg(info['e_ori_norm']):.1f}°"
                  f"  d_eff={info['d_effective_min']:.4f}  ori_w={info['ori_w']:.2f}")
        if term or trunc:
            print(f"  → 종료 success_pos={info['success_pos']} collision={info['collision']}")
            break
    print(f"\n누적 보상: {ep_r:.3f}  sr_pos={env.get_success_rate_pos():.2f}")
