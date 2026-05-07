"""
waypoint_env.py — Cartesian 웨이포인트 기반 Reach 환경

기존 Δq 방식(500스텝/에피소드) 대비:
  - 에피소드당 결정 횟수: 500 → 15~20 (credit assignment 극적 단순화)
  - 각 결정 = 의미 있는 공간 이동 (최대 10cm)
  - Sparse reward 내성 강화: 짧은 시퀀스 → SAC가 연결 관계 쉽게 학습

Action  3D : [dx, dy, dz] ∈ [-1,1]^3  →  TCP를 dp = action * max_wp_dist 방향으로 이동
IK         : scipy L-BFGS-B, 현재 q warm-start (실패 시 제자리 유지)
Observation 19D : q(6) + e_pos(3) + topk_d(5) + topk_norm(5)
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
    JOINT_LIMITS,
)
from .ros2_interface import ROS2Interface

_TWO_PI   = 2.0 * np.pi
_WS_Z     = (0.10, 0.80)
_WS_R     = (0.20, 0.55)
_AXIS_EXC = 0.12   # 로봇 수직축 근처 제외 반경


class WaypointReachEnv(gym.Env):
    """
    rb3_730es_u Cartesian 웨이포인트 RL 환경.

    Policy는 에피소드당 max_waypoints 번만 결정.
    각 결정마다 scipy IK로 관절각 계산 후 send_joint_positions 실행.
    ros=None 이면 FK 시뮬레이션만으로 동작.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        ros: ROS2Interface | None = None,
        *,
        # 웨이포인트 제어
        max_waypoints: int = 15,
        max_wp_dist: float = 0.10,     # 웨이포인트당 최대 이동 거리 (m)
        min_wp_dist: float = 0.01,     # 이 미만이면 IK 생략 (제자리)
        move_duration: float = 1.5,    # ROS2 관절 이동 시간 (초)
        # 성공 허용 오차
        tol_pos: float = 0.05,
        # IK
        ik_max_iter: int = 100,
        ik_tol: float = 0.02,          # IK 허용 오차 (m). 이 안에 들어오면 성공
        # 보상
        success_bonus: float = 25.0,
        collision_penalty: float = 12.0,
        progress_weight: float = 8.0,
        pos_abs_weight: float = 0.1,   # 매 웨이포인트마다 현재 거리 패널티
        time_penalty_weight: float = 0.3,  # 웨이포인트당 시간 패널티
        safe_margin: float = 0.03,
        safety_weight: float = 0.5,
        # 관측
        topk: int = 5,
        obs_noise_std: float = 0.0,
        # 커리큘럼
        curriculum_r_start: float = 0.10,
        curriculum_r_end: float = 0.55,
        curriculum_episodes: int = 3_000,
        curriculum_r_min: float = 0.08,
        goal_sample_max_tries: int = 50,
        # 초반 쉬운 목표 (성공 경험 확보): 처음 N 에피소드는 목표를 가깝게만 샘플
        easy_goal_episodes: int = 0,   # 0=비활성. 예: 1500
        easy_goal_r_max: float = 0.14, # 쉬운 구간에서 p_end 기준 최대 반경 (m)
        # 초기 자세
        randomize_start: bool = False,
        q0_sample_max_tries: int = 100,
        q0_safe_threshold: float = 0.03,
        q0_move_duration: float = 2.5,
        seed: int | None = None,
    ):
        super().__init__()

        self.ros             = ros
        self.max_waypoints   = int(max_waypoints)
        self.max_wp_dist     = float(max_wp_dist)
        self.min_wp_dist     = float(min_wp_dist)
        self.move_duration   = float(move_duration)
        self.tol_pos         = float(tol_pos)
        self.ik_max_iter     = int(ik_max_iter)
        self.ik_tol          = float(ik_tol)

        self.success_bonus        = float(success_bonus)
        self.collision_penalty    = float(collision_penalty)
        self.progress_weight      = float(progress_weight)
        self.pos_abs_weight       = float(pos_abs_weight)
        self.time_penalty_weight  = float(time_penalty_weight)
        self.safe_margin          = float(safe_margin)
        self.safety_weight        = float(safety_weight)

        self.topk          = int(topk)
        self.obs_noise_std = float(obs_noise_std)

        self.curriculum_r_start    = float(curriculum_r_start)
        self.curriculum_r_end      = float(curriculum_r_end)
        self.curriculum_episodes   = int(curriculum_episodes)
        self.curriculum_r_min      = float(curriculum_r_min)
        self.goal_sample_max_tries = int(goal_sample_max_tries)
        self.easy_goal_episodes   = int(easy_goal_episodes)
        self.easy_goal_r_max      = float(easy_goal_r_max)

        self.randomize_start      = bool(randomize_start)
        self.q0_sample_max_tries  = int(q0_sample_max_tries)
        self.q0_safe_threshold    = float(q0_safe_threshold)
        self.q0_move_duration     = float(q0_move_duration)

        self.joint_limits = np.asarray(JOINT_LIMITS, dtype=np.float32)
        self._seed        = seed
        self.np_random    = None

        # obs 19D: q(6) + e_pos(3) + topk_d(5) + topk_norm(5)
        obs_dim = 6 + 3 + topk + topk
        self.action_space      = spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)

        # 에피소드 상태
        self.q              = np.zeros(6, dtype=np.float32)
        self.p_goal         = np.zeros(3, dtype=np.float32)
        self.episode_count  = 0
        self.waypoint_count = 0
        self.total_waypoints = 0
        self._cache: dict[str, Any] = {}
        self._sr_buf: deque = deque(maxlen=100)

        if self.ros is not None:
            r  = np.random.uniform(max(_WS_R[0], _AXIS_EXC), _WS_R[1])
            th = np.random.uniform(0, _TWO_PI)
            z  = np.random.uniform(_WS_Z[0], _WS_Z[1])
            self.ros.spawn_goal_marker(r * np.cos(th), r * np.sin(th), z)

    # ── 유틸리티 ──────────────────────────────────────────────────

    def _clip_q(self, q: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(q, dtype=np.float32),
                       self.joint_limits[:, 0], self.joint_limits[:, 1])

    def _curriculum_radius(self) -> float:
        t = min(self.episode_count / self.curriculum_episodes, 1.0) \
            if self.curriculum_episodes > 0 else 1.0
        return (1.0 - t) * self.curriculum_r_start + t * self.curriculum_r_end

    def get_success_rate(self) -> float:
        return float(sum(self._sr_buf) / len(self._sr_buf)) if self._sr_buf else 0.0

    # ── IK ────────────────────────────────────────────────────────

    def _ik_solve(self, target_pos: np.ndarray) -> np.ndarray | None:
        """
        target_pos (3D Cartesian) → joint angles q (6D).
        scipy L-BFGS-B로 FK 오차 최소화. 현재 q warm-start 포함 4회 시도.
        ik_tol * 2 오차 이내면 반환, 이 이상이면 None (제자리 유지).
        """
        try:
            from scipy.optimize import minimize as _sp_min
        except ImportError:
            return None

        t64    = target_pos.astype(np.float64)
        bounds = list(zip(self.joint_limits[:, 0].tolist(),
                          self.joint_limits[:, 1].tolist()))

        best_q, best_err = None, np.inf

        inits: list[np.ndarray] = [self.q.astype(np.float64)]
        inits.append(np.zeros(6, dtype=np.float64))
        for _ in range(4):
            inits.append(self.np_random.uniform(-np.pi / 3, np.pi / 3, 6))

        for q0 in inits:
            try:
                res = _sp_min(
                    lambda q: float(np.sum((fk_full(q)[0][:3, 3] - t64) ** 2)),
                    q0,
                    method="L-BFGS-B",
                    bounds=bounds,
                    options={"maxiter": self.ik_max_iter, "ftol": 1e-10},
                )
                if res.fun < best_err:
                    best_err = res.fun
                    best_q   = res.x.astype(np.float32)
                if best_err < self.ik_tol ** 2:
                    break
            except Exception:
                continue

        if best_q is not None and best_err < (self.ik_tol * 2.0) ** 2:
            return self._clip_q(best_q)
        return None

    # ── FK → obs ──────────────────────────────────────────────────

    def _compute_all(self) -> np.ndarray:
        T07, joints, _, _ = fk_full(self.q)
        p_end = T07[:3, 3].astype(np.float32)
        e_pos = (self.p_goal - p_end).astype(np.float32)

        pts, radii = link_collision_points(joints, T07)
        D_surf     = link_surface_distance_matrix(pts, radii)
        d_eff      = float(np.nanmin(D_surf))
        topk_d, topk_norm = topk_surface_distances(D_surf, k=self.topk)

        obs = np.concatenate([self.q, e_pos, topk_d, topk_norm]).astype(np.float32)
        if self.obs_noise_std > 0.0:
            obs += self.np_random.normal(0, self.obs_noise_std,
                                         size=obs.shape).astype(np.float32)

        self._cache = dict(p_end=p_end, e_pos=e_pos, d_eff=d_eff, pts=pts)
        return obs

    # ── 목표 샘플 ─────────────────────────────────────────────────

    def _sample_goal(self, p_end: np.ndarray) -> np.ndarray:
        r_max = self._curriculum_radius()
        # 초반: 목표를 가깝게만 두어 IK+짧은 에피소드로도 성공 가능하게 함
        if self.easy_goal_episodes > 0 and self.episode_count <= self.easy_goal_episodes:
            r_max = min(r_max, self.easy_goal_r_max)
        r_min = min(max(self.curriculum_r_min, self.tol_pos * 1.5),
                    max(r_max - 1e-6, 0.0))
        z_lo, z_hi = _WS_Z
        r_lo, r_hi = _WS_R

        for _ in range(self.goal_sample_max_tries):
            v = self.np_random.normal(size=3)
            n = float(np.linalg.norm(v))
            if n < 1e-9:
                continue
            g  = (p_end + v / n * self.np_random.uniform(r_min, r_max)).astype(np.float32)
            hd = float(np.linalg.norm(g[:2]))
            if _AXIS_EXC <= hd <= r_hi and z_lo <= g[2] <= z_hi:
                return g

        # fallback: 절대 작업공간 직접 샘플
        th = self.np_random.uniform(0.0, _TWO_PI)
        hr = self.np_random.uniform(max(r_lo, _AXIS_EXC), r_hi)
        return np.array([hr * np.cos(th), hr * np.sin(th),
                         self.np_random.uniform(z_lo, z_hi)], dtype=np.float32)

    # ── Gym API ───────────────────────────────────────────────────

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            super().reset(seed=seed)
            self.np_random = np.random.default_rng(seed)
        elif self.np_random is None:
            self.np_random = np.random.default_rng(self._seed)

        self.waypoint_count = 0
        self.episode_count += 1

        if self.ros is not None:
            self.ros.episode_reset()

        if self.randomize_start:
            lo, hi  = self.joint_limits[:, 0], self.joint_limits[:, 1]
            best_q  = np.zeros(6, dtype=np.float32)
            best_d  = -np.inf
            for _ in range(self.q0_sample_max_tries):
                q_try    = self.np_random.uniform(lo, hi).astype(np.float32)
                T_try, jts, _, _ = fk_full(q_try)
                pts, radii   = link_collision_points(jts, T_try)
                d = float(np.nanmin(link_surface_distance_matrix(pts, radii)))
                if d > best_d:
                    best_d, best_q = d, q_try.copy()
                if d > self.q0_safe_threshold:
                    break
            if self.ros is not None:
                self.ros.send_joint_positions(best_q, duration_sec=self.q0_move_duration)
                self.ros.wait_for_joint_target(
                    best_q,
                    tolerance_rad=0.06,
                    timeout_sec=max(self.q0_move_duration * 3.0, 6.0),
                )
                self.q = self.ros.get_joint_pos()
            else:
                self.q = best_q
        else:
            self.q = (self.ros.get_joint_pos() if self.ros is not None
                      else np.zeros(6, dtype=np.float32))

        obs        = self._compute_all()
        p_end      = self._cache["p_end"]
        self.p_goal = self._sample_goal(p_end)

        if self.ros is not None:
            self.ros.move_goal_marker(*self.p_goal.tolist())

        obs  = self._compute_all()
        info = {
            "p_goal"          : self.p_goal.copy(),
            "p_end"           : self._cache["p_end"].copy(),
            "e_pos_norm"      : float(np.linalg.norm(self._cache["e_pos"])),
            "d_effective_min" : self._cache["d_eff"],
            "episode_count"   : self.episode_count,
            "curriculum_r_max": self._curriculum_radius(),
            "sr"              : self.get_success_rate(),
            "easy_goal_active": bool(
                self.easy_goal_episodes > 0 and self.episode_count <= self.easy_goal_episodes
            ),
        }
        return obs, info

    def step(self, action: np.ndarray):
        self.waypoint_count  += 1
        self.total_waypoints += 1

        a         = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        prev_dist = float(np.linalg.norm(self._cache.get("e_pos", np.zeros(3))))
        current_tcp = self._cache.get("p_end", np.zeros(3, dtype=np.float32))

        # action → Cartesian 변위 → 목표 TCP
        dp      = a * self.max_wp_dist
        dp_norm = float(np.linalg.norm(dp))
        ik_done = False

        if dp_norm >= self.min_wp_dist:
            # workspace 클램핑
            target = (current_tcp + dp).astype(np.float32)
            target[2] = float(np.clip(target[2], _WS_Z[0], _WS_Z[1]))
            r_xy = float(np.linalg.norm(target[:2]))
            if r_xy > _WS_R[1]:
                target[:2] *= _WS_R[1] / r_xy
            elif r_xy < _AXIS_EXC and r_xy > 1e-6:
                target[:2] *= _AXIS_EXC / r_xy

            q_ik = self._ik_solve(target)
            # IK 실패 시 반스텝으로 한 번 더 시도 (정책 출력은 유지, 이동만 축소)
            if q_ik is None and dp_norm >= self.min_wp_dist * 2:
                half = (current_tcp + 0.5 * dp).astype(np.float32)
                half[2] = float(np.clip(half[2], _WS_Z[0], _WS_Z[1]))
                r_h = float(np.linalg.norm(half[:2]))
                if r_h > _WS_R[1]:
                    half[:2] *= _WS_R[1] / r_h
                elif r_h < _AXIS_EXC and r_h > 1e-6:
                    half[:2] *= _AXIS_EXC / r_h
                q_ik = self._ik_solve(half)

            if q_ik is not None:
                if self.ros is not None:
                    self.ros.send_joint_positions(q_ik, duration_sec=self.move_duration)
                    # duration 짧을 때 다음 IK가 겹치면 시각적으로 "가다 멈춤" → 실제 도달까지 대기
                    self.ros.wait_for_joint_target(
                        q_ik,
                        tolerance_rad=0.05,
                        timeout_sec=max(self.move_duration * 4.0, 5.0),
                    )
                    self.q = self.ros.get_joint_pos()
                else:
                    self.q = q_ik
                ik_done = True
            # IK 실패 시 q 변경 없이 진행 (작은 패널티로 학습)

        obs       = self._compute_all()
        curr_dist = float(np.linalg.norm(self._cache["e_pos"]))
        d_eff     = self._cache["d_eff"]

        # 종료 판정
        collision  = d_eff <= 0.0
        success    = curr_dist <= self.tol_pos
        truncated  = self.waypoint_count >= self.max_waypoints
        terminated = bool(collision or success)

        # 보상
        r_progress = self.progress_weight * (prev_dist - curr_dist)
        r_abs      = -self.pos_abs_weight * curr_dist
        r_time     = -self.time_penalty_weight
        r_safety   = (-self.collision_penalty if collision
                      else -self.safety_weight * max(0.0, self.safe_margin - d_eff))
        r_ik_fail  = -0.5 if (dp_norm >= self.min_wp_dist and not ik_done) else 0.0
        r_success  = self.success_bonus if success else 0.0
        reward     = float(r_progress + r_abs + r_time + r_safety + r_ik_fail + r_success)

        if terminated or truncated:
            self._sr_buf.append(int(success))
            if self.ros is not None:
                try:
                    self.ros.pause_physics()
                except Exception:
                    pass

        info = {
            "p_goal"          : self.p_goal.copy(),
            "p_end"           : self._cache["p_end"].copy(),
            "e_pos_norm"      : curr_dist,
            "d_effective_min" : d_eff,
            "collision"       : collision,
            "success_pos"     : success,
            "waypoint_count"  : self.waypoint_count,
            "total_waypoints" : self.total_waypoints,
            "curriculum_r_max": self._curriculum_radius(),
            "sr"              : self.get_success_rate(),
            "ik_done"         : ik_done,
            "reward_used"     : reward,
            "r_progress"      : r_progress,
            "r_success"       : r_success,
            "r_safety"        : r_safety,
        }
        return obs, reward, terminated, truncated, info

    def render(self):
        pass


# ── 동작 확인 (Gazebo 없이) ───────────────────────────────────────

if __name__ == "__main__":
    env = WaypointReachEnv(ros=None, seed=0, max_waypoints=10, randomize_start=False)
    obs, info = env.reset()
    print(f"obs: {obs.shape}  e_pos={info['e_pos_norm']:.4f}m")

    total_r = 0.0
    for t in range(10):
        a   = np.random.uniform(-1, 1, size=3).astype(np.float32)
        obs, r, term, trunc, info = env.step(a)
        total_r += r
        print(f"[{t:2d}] r={r:+.3f}  e={info['e_pos_norm']:.4f}m"
              f"  ik={info['ik_done']}  sr={info['sr']:.2f}")
        if term or trunc:
            print(f"  → success={info['success_pos']}  collision={info['collision']}")
            break
    print(f"누적 보상: {total_r:.3f}")
