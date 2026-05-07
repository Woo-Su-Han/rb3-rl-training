"""
single_robot_env.py — rb3_730es_u 테이블 장애물 회피 Reach 환경

================================================================================
Task
================================================================================
  로봇 1의 TCP를 테이블 위 목표 위치로 이동.
  장애물: 테이블 1, 테이블 2, 로봇 2, 바닥/받침대, 자기 자신

================================================================================
Observation  29D
================================================================================
  q_norm       (6)  : 관절 각도 / π  → [-1, 1]
  e_pos        (3)  : (goal - task point) [m], clip(-1.5, 1.5)
  tcp_pos      (3)  : task point 위치 [m], clip(-1, 1)
  topk_d       (5)  : 자기 충돌 캡슐 표면 거리 top-5 (작을수록 가까움)
  topk_norm    (5)  : 링크 쌍 인덱스 [0,1]
  d_ext        (4)  : [d_table1*, d_table2*, d_robot2, d_floor] clip/0.4
                        (* 테이블 AABB와 y_4×2 / thong 소물 중 최소 표면거리)
  e_ori        (3)  : 테이블 모드=회전 오차. demo7_place=[2·step/max−1, 0, 0] (경과 시간, 29D 유지)

================================================================================
Action  6D : Δq
================================================================================
  a ∈ [-1, 1]^6
  dq_max_* / ddq_max_* 가 None 이면 rb3_730es_u joint.yaml(URDF와 동일)의 velocity[rad/s]×step_sleep,
  및 joint lower/upper 로 스텝 상한을 맞춤.
  dq[:3] = a[:3] * dq_max_pos  (base/shoulder/elbow)
  dq[3:] = a[3:] * dq_max_ori  (wrist1–3)

================================================================================
Reward
================================================================================
  r_progress   : 목표 거리 감소 비례
  r_success    : 목표 도달 보너스
  r_self_coll  : 자기 충돌 패널티 (soft + hard)
  r_ext_coll   : 외부 장애물 패널티 (soft + hard)
  r_time       : 스텝 당 시간 패널티 (goal_mode=demo7_place 에서 빠른 궤적 유도에 주로 사용)

  goal_mode=demo7_place 추가 항:
    r_demo7_fast : G2 위치 성공 시 (max_steps−t)/max_steps × demo7_success_time_bonus_scale (빨리 도착할수록 큼)
    TCP z축: 목표 R 클램프 + 매 스텝 관절 이동을 원추 안으로 제한 (보상 아님, demo7_goal_tool_z_cone_deg)
    성공 판정: 위치만(tol_pos). PLACE는 TCP 대신 **그리퍼 끝(task point)** 이 목표에
      도달해야 하며, 들고 있는 웨더스트립 대표점도 충돌 검사에 포함한다.

================================================================================
Curriculum (SR-based)
================================================================================
  P1: y_range 좁게 (테이블 가장자리), z 높게 → 쉬운 목표
  P2: y_range 넓게, z 다양 → 전체 테이블 위 공간
  success rate 이 sr_advance_thresh 이상이면 다음 단계로 자동 전환

================================================================================
랜덤 시작 (randomize_start=True)
================================================================================
  FK에서만 검사: 자기/외부 장애물 클리어런스, 어깨 기준 도달 반경, 테이블 쪽 TCP 박스,
  (옵션) 조작도 μ 하한, (옵션) 시작 TCP—목표 거리 + 목표 IK 도달성(_reachable)
  Gazebo로는 통과한 q0 를 한 번만 전송
"""

from __future__ import annotations

import logging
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
    tcp_manipulability_mu,
    solve_tcp_position_ik_dls,
    orientation_error_rotvec,
    JOINT_LIMITS,
    rb3_resolve_step_dq_ddq,
)
from .ros2_interface import ROS2Interface, HOME_Q
from .scene_obstacles import (
    TABLE1_GOAL, TABLE2_GOAL,
    TABLE1_TOP_Z, TABLE2_TOP_Z,
    Y4_025_MIN, Y4_025_MAX, Y4_075_MIN, Y4_075_MAX,
    ROBOT1_WORLD,
    ROBOT2_MIN, ROBOT2_MAX,
    compute_ext_obstacle_dists,
    any_ext_collision,
    ext_safety_reward,
    WORKSPACE_X_MIN, WORKSPACE_X_MAX, WORKSPACE_Z_MAX, WORKSPACE_MARGIN,
    workspace_reward,
    workspace_min_clearance_m,
    RB3_730ES_MAX_REACH_M,
    RB3_730ES_AREA_A_RADIUS_M,
    RB3_730ES_AREA_A_GOAL_MARGIN_M,
    tcp_in_manual_singular_zone_xy,
    singular_zone_tcp_reward,
    rb3_730es_max_payload_kg,
)

_TWO_PI = 2.0 * np.pi


# ── SO(3) 헬퍼 (방향 목표 샘플링용) ─────────────────────────────────

def _so3_skew(v: np.ndarray) -> np.ndarray:
    v = v.reshape(3,)
    return np.array([
        [0.0,   -v[2],  v[1]],
        [v[2],   0.0,  -v[0]],
        [-v[1],  v[0],  0.0],
    ], dtype=float)


def _so3_rotvec_to_R(w: np.ndarray) -> np.ndarray:
    """회전벡터(axis*angle) → 회전행렬 (Rodrigues 공식)."""
    w = np.asarray(w, dtype=float).reshape(3,)
    theta = float(np.linalg.norm(w))
    if theta < 1e-12:
        return np.eye(3, dtype=float)
    k = w / theta
    K = _so3_skew(k)
    return np.eye(3) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)


def _so3_project(R: np.ndarray) -> np.ndarray:
    """근사 회전행렬을 SVD로 SO(3)에 투영."""
    U, _, Vt = np.linalg.svd(np.asarray(R, dtype=float).reshape(3, 3))
    R_p = U @ Vt
    if np.linalg.det(R_p) < 0:
        U[:, -1] *= -1.0
        R_p = U @ Vt
    return R_p


def _so3_clip_norm(v: np.ndarray, max_norm: float) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-12 or n <= max_norm:
        return v
    return v * (max_norm / n)


def _dist_point_capsule(
    p: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    r: float,
) -> float:
    """점 p ~ 캡슐(선분 a–b, 반지름 r) 최단거리. r=0이면 선분 거리."""
    p = np.asarray(p, dtype=np.float64).reshape(3)
    a = np.asarray(a, dtype=np.float64).reshape(3)
    b = np.asarray(b, dtype=np.float64).reshape(3)
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-18:
        return max(0.0, float(np.linalg.norm(p - a)) - max(0.0, r))
    t = float(np.dot(p - a, ab)) / denom
    t = float(np.clip(t, 0.0, 1.0))
    c = a + t * ab
    return max(0.0, float(np.linalg.norm(p - c)) - max(0.0, r))


def _tcp_goal_dist_with_gripper_cylinder(
    goal: np.ndarray,
    tcp: np.ndarray,
    tcp_R: np.ndarray,
    *,
    length_m: float,
    radius_m: float,
    axis_sign: float,
) -> float:
    """목표점 ~ TCP에 붙은 그리퍼(툴 z축으로 length_m, 반지름 radius_m 캡슐 근사) 최단거리 [m]."""
    if float(length_m) <= 1e-12:
        g = np.asarray(goal, dtype=np.float64).reshape(3)
        t = np.asarray(tcp, dtype=np.float64).reshape(3)
        return float(np.linalg.norm(g - t))
    z = np.asarray(tcp_R[:, 2], dtype=np.float64).reshape(3)
    zn = float(np.linalg.norm(z))
    u = (float(axis_sign) * z / max(zn, 1e-12)).reshape(3)
    t0 = np.asarray(tcp, dtype=np.float64).reshape(3)
    t1 = t0 + float(length_m) * u
    return _dist_point_capsule(
        np.asarray(goal, dtype=np.float64).reshape(3),
        t0,
        t1,
        float(max(0.0, radius_m)),
    )


# 도달 가능성 검사 상수 (FK chain 기반)
_IK_BASE_Z: float = 0.1453
_IK_L1: float     = float(np.hypot(0.00645, 0.286))  # ≈ 0.2861
_IK_L_FORE: float = 0.344
_IK_L_TCP: float  = 0.1
_IK_ARM_MAX: float = _IK_L1 + _IK_L_FORE + _IK_L_TCP  # ≈ 0.730 (설명서 RB3-730ES 도달과 동일 스케일)

# 랜덤 초기 자세: TCP가 테이블 Reach 과제 근처(FK)에 있도록 하는 느슨한 AABB [m]
_Q0_TCP_BOX_MIN = np.array([-0.30, -0.80, 0.04], dtype=np.float32)
_Q0_TCP_BOX_MAX = np.array([0.55, 0.80, 0.72], dtype=np.float32)

# demo7_place G1(thong) TCP 정위치 IK: HOME 단일 시드만 쓰면 수렴 실패 → HOME_Q로 시작하는 문제 빈번
_DEMO7_G1_IK_SEED_DELTAS = np.array(
    [
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.42, 0.18, 0.22, 0.0, 0.0, 0.0],
        [-0.35, 0.28, -0.18, 0.0, 0.0, 0.0],
        [0.28, -0.22, 0.16, 0.15, -0.12, 0.0],
        [0.55, 0.05, 0.28, 0.0, 0.0, 0.0],
        [-0.20, -0.35, 0.12, 0.0, 0.0, 0.20],
    ],
    dtype=np.float64,
)
_DEMO7_G1_IK_ACCEPT_TCP_POS_M: float = 0.055  # FK TCP~G1 [m] (기존 25mm는 실패·HOME 폴백이 잦음)
_DEMO7_G1_IK_MAX_ITERS: int = 320
# 장애물 회피 정제 후에도 허용할 G1 위치 추가 오차 [m]
_DEMO7_START_TCP_SLACK_M: float = 0.022


def _refine_q_for_demo7_g1_pose(
    q_seed: np.ndarray,
    p_tgt: np.ndarray,
    R_tgt: np.ndarray,
    *,
    ori_weight: float = 2.2,
    maxiter: int = 100,
    sky_up_unit: np.ndarray | None = None,
    max_sky_dot: float = 0.0,
    sky_weight: float = 12.0,
) -> np.ndarray | None:
    """G1 위치 유지하면서 TCP z축을 ``R_tgt`` 의 툴 z축에 가깝게 — 테이블 향 데모 자세에 맞춤.

    위치 IK만 쓰면 손목 자세가 홈에 가까울 수 있어, scipy L-BFGS-B 로 소폭 정제.
    ``sky_up_unit`` 이 있으면 ``dot(z_tcp, sky_up) <= max_sky_dot`` 를 패널티로 넣어 ‘하늘’ 자세 억제.
    scipy 없거나 실패 시 None.
    """
    try:
        from scipy.optimize import minimize as _sp_minimize
    except ImportError:
        return None
    p_tgt = np.asarray(p_tgt, dtype=np.float64).reshape(3)
    R_tgt = np.asarray(R_tgt, dtype=np.float64).reshape(3, 3)
    zt = R_tgt[:, 2].astype(np.float64)
    zt = zt / max(float(np.linalg.norm(zt)), 1e-12)
    lo = JOINT_LIMITS[:, 0].astype(np.float64)
    hi = JOINT_LIMITS[:, 1].astype(np.float64)
    bounds = [(float(lo[i]), float(hi[i])) for i in range(6)]
    x0 = np.clip(np.asarray(q_seed, dtype=np.float64).reshape(6), lo, hi)
    sup = None if sky_up_unit is None else np.asarray(sky_up_unit, dtype=np.float64).reshape(3)
    if sup is not None:
        sn = float(np.linalg.norm(sup))
        sup = sup / max(sn, 1e-12)
    md = float(max_sky_dot)

    def _obj(qv: np.ndarray) -> float:
        T = fk_full(np.asarray(qv, dtype=np.float64))[0]
        ep = T[:3, 3].astype(np.float64) - p_tgt
        z = T[:3, 2].astype(np.float64)
        zn = float(np.linalg.norm(z))
        z = z / max(zn, 1e-12)
        ang = float(np.arccos(np.clip(float(np.dot(z, zt)), -1.0, 1.0)))
        c = float(np.dot(ep, ep)) + ori_weight * (ang * ang)
        if sup is not None:
            sxy = float(np.dot(z, sup))
            if sxy > md:
                c += sky_weight * (sxy - md) ** 2
        return c

    res = _sp_minimize(
        _obj,
        x0,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": int(maxiter), "ftol": 1e-9},
    )
    q_out = np.asarray(res.x, dtype=np.float32)
    p0 = fk_full(x0)[0][:3, 3].astype(np.float64)
    p1 = fk_full(q_out.astype(np.float64))[0][:3, 3].astype(np.float64)
    if float(np.linalg.norm(p1 - p_tgt)) > float(np.linalg.norm(p0 - p_tgt)) + 0.004:
        return None
    return q_out


def _reachable_wrist0(goal: np.ndarray, tol: float = 0.07) -> bool:
    """wrist 고정(q4=q5=q6=0) 상태에서 목표 도달 가능성 해석 IK."""
    gx, gy, gz = float(goal[0]), float(goal[1]), float(goal[2])
    r   = np.hypot(gx, gy)
    dz  = gz - _IK_BASE_Z
    L2  = _IK_L_FORE + _IK_L_TCP
    d2  = r * r + dz * dz
    cos_q3 = (d2 - _IK_L1 ** 2 - L2 ** 2) / (2.0 * _IK_L1 * L2)
    if abs(cos_q3) > 1.0:
        return False
    q1 = float(np.arctan2(gy, gx))
    for sign in (1.0, -1.0):
        q3 = sign * float(np.arccos(float(np.clip(cos_q3, -1.0, 1.0))))
        q2 = float(np.arctan2(r, dz) -
                   np.arctan2(L2 * np.sin(q3), _IK_L1 + L2 * np.cos(q3)))
        if not (-np.pi <= q2 <= np.pi and -np.pi <= q3 <= np.pi):
            continue
        q_test = np.array([q1, q2, q3, 0.0, 0.0, 0.0], dtype=np.float32)
        T07, _, _, _ = fk_full(q_test)
        if float(np.linalg.norm(T07[:3, 3] - goal)) < tol:
            return True
    return False


def _reachable(goal: np.ndarray, tol: float = 0.07) -> bool:
    """6-DOF goal 도달 가능성 검사."""
    g64 = goal.astype(np.float64)
    # 설명서 1.7 Area A: 기준축 주변 r<150 mm 구간은 목표로 금지 (Move L 특이·급가속 위험)
    if tcp_in_manual_singular_zone_xy(
        g64, radius_m=RB3_730ES_AREA_A_RADIUS_M, margin_m=RB3_730ES_AREA_A_GOAL_MARGIN_M
    ):
        return False
    shoulder = np.array([0.0, 0.0, _IK_BASE_Z], dtype=np.float64)
    if float(np.linalg.norm(g64 - shoulder)) > min(_IK_ARM_MAX, RB3_730ES_MAX_REACH_M) + 0.005:
        return False
    if _reachable_wrist0(goal, tol=tol):
        return True
    try:
        from scipy.optimize import minimize as _sp_minimize
    except ImportError:
        return True
    bounds = [(-np.pi, np.pi)] * 6
    rng    = np.random.default_rng()
    for _ in range(3):
        q0 = rng.uniform(-np.pi, np.pi, 6)
        try:
            res = _sp_minimize(
                lambda q: float(np.sum((fk_full(q)[0][:3, 3] - g64) ** 2)),
                q0, method="L-BFGS-B", bounds=bounds,
                options={"maxiter": 60, "ftol": 1e-8},
            )
            if res.fun < tol ** 2:
                return True
        except Exception:
            continue
    return False


class RobotReachEnv(gym.Env):
    """
    rb3_730es_u 로봇 팔 테이블 Reach 환경.

    Observation  : 29D
    Action       : 6D Δq (dq_max/ddq_max 기본값 None이면 joint.yaml URDF 속도·각도한계 반영)
    Goal         : 테이블 1/2 임의(table) 또는 demo7_place(시작 TCP=빨간 G1, 도달=목표2)
    Obstacles    : 테이블 1/2, 로봇 2, 바닥/받침대, 자기 충돌
    설명서 1.7: Area A(기준축 r≤150 mm) 목표 금지, manual_limits_hard_clip 시 Δq 축소로 TCP 침입 차단
    설명서 1.8: tcp_payload_mass_kg>0 이면 CoG–플랜지 거리 대비 가반 곡선 검사(패널티; 종료는 옵션)
    ros=None 이면 ROS2 없이 FK 시뮬레이션만으로 동작 (--no-ros 모드).
    """

    metadata = {"render_modes": ["human"], "render_fps": 30}

    # Obs 차원
    # demo7_place: e_ori 10칸 = phase/base/axis/endpoint scalar + endpoint error vector(6)
    OBS_DIM = 36   # q_norm(6) + e_pos(3) + tcp_pos(3) + topk_d(5) + topk_norm(5) + d_ext(4) + e_ori(10)

    def __init__(
        self,
        ros: ROS2Interface | None = None,
        *,
        # ── 동작 ──────────────────────────────────────────────────
        step_sleep: float           = 0.12,
        # None → rb3_730es_u joint.yaml URDF limit velocity×step_sleep (가속은 yaml 미기재로 dq 비율)
        dq_max_pos: float | None    = None,
        dq_max_ori: float | None    = None,
        ddq_max_pos: float | None   = None,
        ddq_max_ori: float | None   = None,
        # 거리 비례 스텝 스케일
        adaptive_dq_scale: bool     = True,
        adaptive_dq_dist_ref: float = 0.20,
        adaptive_dq_min_scale: float= 0.30,
        adaptive_dq_max_scale: float= 2.20,
        # ── 성공 허용 오차 ────────────────────────────────────────
        tol_pos: float              = 0.05,
        # TCP 앞 그리퍼: 툴 z축(R[:,2]) 방향 선분 [TCP, TCP+L·û] + 반지름 R 캡슐까지의 거리로
        # 진행/성공/적응형 스텝 판정 (L=0이면 기존과 동일하게 TCP 점~목표 거리)
        gripper_cylinder_length_m: float = 0.20,
        gripper_cylinder_radius_m: float = 0.0,
        gripper_cylinder_axis_sign: float = 1.0,
        carried_object_length_m: float = 0.0,
        carried_object_radius_m: float = 0.0,
        carried_object_sag_m: float = 0.0,
        carried_object_axis_index: int = 0,
        carried_object_axis_sign: float = 1.0,
        # ── 에피소드 ──────────────────────────────────────────────
        max_steps: int              = 500,
        topk: int                   = 5,
        # ── 보상 ─────────────────────────────────────────────────
        progress_weight: float      = 10.0,
        success_bonus: float        = 25.0,
        # 자기 충돌
        self_collision_penalty: float= 8.0,
        self_safe_margin: float      = 0.03,
        self_safety_weight: float    = 0.4,
        self_coll_tol: float         = -0.005,
        # 외부 장애물 충돌
        ext_collision_penalty: float = 8.0,
        ext_safety_weight: float     = 0.3,
        ext_coll_tol: float          = -0.005,
        # 물리적 작업 공간 경계 (x±1.02m/204cm, z_max=1.18m/118cm)
        ws_collision_penalty: float  = 8.0,
        ws_safety_weight: float      = 0.3,
        ws_coll_tol: float           = 0.0,
        # TCP 최저 높이 (테이블 상면 아래로 내려가지 못하게)
        tcp_min_z: float             = TABLE2_TOP_Z,  # 0.110m (FK 기준)
        # 하드 종료: tcp_z < tcp_min_z - margin (양수면 FK/Gazebo 오차로 인한 즉시 종료 완화)
        tcp_floor_terminate_margin: float = 0.0,
        tcp_floor_penalty: float     = 8.0,
        tcp_floor_margin: float      = 0.05,   # soft penalty 시작 높이 여유
        tcp_floor_weight: float      = 0.3,
        terminate_on_tcp_floor: bool = True,
        # 특이점(팔 완전 펼침 등): TCP 조작도 μ가 낮을수록 패널티
        singularity_weight: float    = 1.2,
        singularity_mu_soft: float   = 0.028,  # μ 이하 구간에서 제곱 패널티 (FK m 단위 스케일)
        # 시간 패널티
        time_penalty_weight: float   = 0.01,
        # 액션 정규화
        action_l2_weight: float      = 0.002,
        action_smooth_weight: float  = 0.002,
        # ── 방향(orientation) 학습 ────────────────────────────────
        # ori_progress_weight > 0 이면 TCP 방향 오차 감소에 보상 제공
        # 목표 방향: HOME_Q 자세의 TCP 방향 (테이블 위 자연스러운 도달 자세)
        ori_progress_weight: float   = 0.0,
        tol_ori: float               = 0.30,  # 방향 성공 허용 오차 [rad]
        # 방향 목표 모드: "fixed" | "random" | "moving"
        #   fixed  : HOME_Q TCP 방향 고정 (RT1 기본)
        #   random : 에피소드마다 HOME_Q 기준 ±goal_ori_angle_max 내 랜덤 방향
        #   moving : 에피소드 진행 중 방향 목표가 부드럽게 움직임 (RT3 고급)
        goal_ori_mode: str           = "fixed",
        goal_ori_angle_max: float    = np.pi,   # "random" 모드: 최대 회전 각도 [rad]
        # moving 모드 파라미터 (target_obstacle_6dof_v2 참고)
        moving_ori_speed_max: float        = 1.5,   # [rad/s]
        moving_ori_accel_max: float        = 4.0,   # [rad/s²]
        moving_ori_speed_mean: float       = 0.8,   # desired ω 평균
        moving_ori_speed_std: float        = 0.25,  # desired ω 표준편차
        moving_ori_resample_period: float  = 0.6,   # desired ω 재샘플 주기 [s]
        moving_ori_noise_std: float        = 0.30,  # 가속도 노이즈
        # ── 목표 샘플링 ───────────────────────────────────────────
        goal_max_tries: int          = 80,
        # 어느 테이블을 목표로 쓸지: "both" | "table1" | "table2"
        goal_table: str              = "both",
        # 워크스페이스 직접 지정 시 테이블 기반 샘플링 대신 사용
        # {"x": (lo, hi), "y": (lo, hi), "z": (lo, hi)}  — RT3 등 넓은 반경용
        goal_workspace: dict | None  = None,
        # goal_mode "demo7_place": 빨간 구=G1 웨더스트립 중심, 초록 구=G2 웨더스트립 중심
        goal_mode: str               = "table",
        demo7_tcp_goal_offset: np.ndarray | None = None,  # (3,) m, FK TCP 목표 공통 이동
        # [rad]×6. None 이고 ``demo7_place_use_recorded_joint_start`` 이면
        # ``demo7_place_episode_start_q_at_g1`` — 시뮬 ``_goal_g1``(thong FK)에 IK, 실기 각은 시드
        demo7_place_q0: np.ndarray | None = None,
        # True 이고 ``demo7_place_q0`` 가 None이면 FK로 G1 TCP에 맞춘 q (``demo7_place_use_recorded_joint_start`` 가 False일 때만)
        demo7_place_start_at_g1: bool = True,
        # demo7_place 에서 ``demo7_place_q0`` 가 None일 때 실기 기록 관절로 채울지 (기본 True). False면 IK 경로
        demo7_place_use_recorded_joint_start: bool = True,
        # 기록 시작 자세가 향하는 쪽: ``table1``(+FK y) / ``table2``(XZ 미러로 −y 쪽)
        demo7_place_start_facing: str = "table2",
        # demo7_place 보상 전용 (goal_mode=demo7_place 만 사용)
        #   성공 시 추가: (max_steps−step)/max_steps × 이 값 (빨리 도착할수록 큼, 0이면 끔)
        demo7_success_time_bonus_scale: float = 0.0,
        #   거리 퍼널: 매 스텝 -w * ||TCP-G2|| (진행보상과 별도로 목표 방향 당김, 0이면 끔)
        demo7_dist_shaping_weight: float = 0.0,
        #   G1→G2 직선이 robot2를 가로지르지 않도록, 먼저 높이와 robot2 clearance를 확보한다.
        #   x/y 방향을 강제하면 TABLE1 쪽 G2 접근을 방해할 수 있으므로 progress는 G2 기준으로 계속 준다.
        demo7_use_safe_region: bool = True,
        demo7_safe_side_x_min: float = 0.20,
        demo7_safe_y_max: float = 0.0,
        demo7_safe_z_min: float = 0.52,
        demo7_safe_robot2_clearance_m: float = 0.16,
        demo7_safe_region_bonus: float = 18.0,
        # safe_region 단계에서도 최종 G2로 가까워지는 보상을 일부 준다.
        # 0이면 기존처럼 안전 구간 통과 전에는 G2 progress를 보지 않는다.
        demo7_safe_final_progress_weight: float = 0.35,
        # PLACE에서 base가 크게 돌아야 하므로 task XY 방위가 G2 방위로 맞아가는 progress를 보상.
        demo7_base_heading_weight: float = 4.0,
        # progress만으로 180도 회전 신호가 약할 때, 뒤 테이블을 바라보는 상태 자체를 선호.
        demo7_base_heading_penalty_weight: float = 0.8,
        # PLACE 시작 자세 기준 base를 사진 top-view 9시→12시 방향으로 직접 유도.
        demo7_base_turn_weight: float = 3.0,
        demo7_base_turn_penalty_weight: float = 0.5,
        demo7_base_turn_direction: float = 1.0,
        demo7_base_turn_target_deg: float = 90.0,
        demo7_base_turn_phase_until_deg: float = 150.0,
        demo7_base_turn_phase_bonus: float = 12.0,
        # base_turn 중반부터 G2 접근 보상을 일부 켜서, 회전 후 정지하지 않고 초록 공을 찾게 한다.
        demo7_base_turn_goal_progress_start_deg: float = 75.0,
        demo7_base_turn_goal_progress_weight: float = 0.0,
        # 보상만으로 q0 action이 약하면 base가 안 도는 문제가 있어, 목표 회전 전까지 q0에 최소 회전 명령을 섞는다.
        demo7_base_turn_action_bias: float = 0.0,
        # 단, robot2와 충분히 떨어져 있을 때만 q0 drive를 켠다. 가까운 상태에서 강제 base 회전을 주면
        # payload가 robot2 쪽을 훑고 지나간다.
        demo7_base_turn_drive_min_robot2_clearance_m: float = 0.0,
        demo7_sector_exit_bonus: float = 10.0,
        # Robot2 사이 통로로 들어가는 것을 막고, 반대쪽으로 크게 돌아가도록 clearance를 강하게 선호.
        demo7_robot2_clearance_margin_m: float = 0.20,
        demo7_robot2_clearance_weight: float = 0.0,
        # final phase에서 초록 공(G2) 접근을 기본 progress보다 더 강하게 준다.
        demo7_final_progress_multiplier: float = 1.0,
        demo7_final_xy_progress_multiplier: float = 0.0,
        demo7_final_x_progress_multiplier: float = 0.0,
        demo7_final_y_progress_multiplier: float = 0.0,
        demo7_final_z_progress_multiplier: float = 0.0,
        demo7_final_near_bonus_radius_m: float = 0.25,
        demo7_final_near_bonus: float = 0.0,
        # 웨더스트립 양끝이 Y지그 양쪽 위에 오도록, carried axis를 FK X축과 정렬한다.
        demo7_carried_axis_align_weight: float = 0.0,
        demo7_carried_axis_align_radius_m: float = 0.40,
        demo7_carried_axis_success_dot: float = 0.0,
        demo7_endpoint_align_weight: float = 0.0,
        demo7_endpoint_success_tol_m: float = 0.055,
        # PLACE에서는 wrist3(q6) 회전이 물체 중심 이동에 거의 필요 없고 payload를 헬리콥터처럼 흔든다.
        demo7_wrist3_dq_scale: float = 1.0,
        demo7_wrist3_step_weight: float = 0.0,
        demo7_wrist3_deviation_weight: float = 0.0,
        # PLACE elbow branch: q3가 이 값보다 커지는 ㄴ자 접힘을 막고, ㄱ자 branch를 선호.
        demo7_elbow_q3_max_rad: float | None = -0.25,
        # 사진 top-view 기준 12시~3시 구간(기본 FK: x>0, y>0)을 task workspace에서 제외.
        demo7_forbid_task_xy_sector: bool = True,
        demo7_forbid_sector_x_min: float = 0.0,
        demo7_forbid_sector_y_min: float = 0.0,
        # 시작 task 방향을 top-view 12시로 보고, 그 오른쪽 12시~3시 부채꼴을 제외한다.
        # 시작점 자체는 grace 반경 안에서 허용해서 reset 직후 deadlock을 막는다.
        demo7_forbid_start_clock_sector: bool = False,
        demo7_forbid_start_sector_grace_m: float = 0.055,
        # 시작 task point 왼쪽에서 robot2까지 이어지는 빈 공간을 task workspace에서 제외.
        # 시작점 자체는 유지해야 하므로 reset 시 저장한 시작 task_pos에서 margin만큼 띄워서 시작한다.
        demo7_forbid_start_robot2_gap: bool = True,
        demo7_forbid_gap_start_margin_m: float = 0.045,
        demo7_forbid_gap_robot2_margin_m: float = 0.080,
        demo7_forbid_sector_penalty: float = 14.0,
        # 목표 회전 R[:,2](TCP z)가 이 각도(°) 이내로 “테이블1 쪽·아래” 축과 정렬되게 clamp
        #   None → demo7_place 에서 45° / 0 이하 → 비활성
        demo7_goal_tool_z_cone_deg: float | None = None,
        demo7_goal_tool_z_center_fk: np.ndarray | None = None,  # None이면 demo7_place_goals 기본축
        # TCP z 가 FK ``+up``(기본 +Z) ‘하늘’ 반구로 향하지 못하게 (박스 등 상부 충돌 방지)
        demo7_forbid_tool_z_sky: bool = True,
        demo7_tool_z_sky_up_axis_fk: np.ndarray | None = None,  # None → [0,0,1] (link0 기준 위)
        demo7_tool_z_max_sky_dot: float = 0.0,  # dot(z_tool, up) <= 이 값 (0=수평 이하만)
        # G2 근처에서는 웨더스트립 중심 도달을 위해 tool-z 제약을 놓기 자세 쪽으로 완화한다.
        # radius<=0 이면 비활성. center None 이면 G2 목표 R[:,2] 방향을 사용한다.
        demo7_tool_z_relax_radius_m: float = 0.0,
        demo7_tool_z_relax_center_fk: np.ndarray | None = None,
        demo7_tool_z_relax_cone_deg: float | None = None,
        demo7_tool_z_relax_max_sky_dot: float | None = None,
        # ── 커리큘럼 ──────────────────────────────────────────────
        # y_delta: 테이블 가장자리에서 안쪽으로 얼마나 들어갈 수 있나
        #   초기: y_delta_start (좁게), 성공률 오르면 y_delta_end (전체)
        y_delta_start: float         = 0.12,   # 초반: 가장자리 0.12m 이내
        y_delta_end: float           = 0.25,   # 최대: 0.25m (테이블 전체)
        z_min_start: float           = 0.25,   # 초반: 높은 위치 목표
        z_min_end: float             = 0.12,   # 최대: 테이블 바로 위 목표
        curriculum_episodes: int     = 2000,
        # SR 기반 자동 전환
        sr_window: int               = 100,
        sr_advance_thresh: float     = 0.65,
        sr_min_episodes: int         = 50,
        # ── 초기 자세 ─────────────────────────────────────────────
        randomize_start: bool        = False,
        q0_safe_threshold: float     = 0.03,
        q0_move_duration: float      = 1.5,
        q0_sample_tries: int         = 200,
        # 랜덤 시작: 외부 장애물 표면 거리 최소 (양수 클리어런스, m)
        q0_ext_clearance: float      = 0.022,
        # 랜덤 시작: 자기 충돌 캡슐 최소 간격 (q0_safe_threshold 와 큰 쪽 적용)
        q0_self_min_clearance: float = 0.035,
        # 랜덤 시작: Yoshikawa μ 하한 (0이면 검사 생략)
        q0_min_manipulability: float = 0.012,
        # 랜덤 시작: TCP가 테이블 쪽 작업 공간 AABB 안에 있을 것
        q0_require_task_tcp_box: bool = True,
        # 랜덤 시작: (q0, goal) 같이 뽑아 시작 TCP—목표 직선거리 상한 (비활성: None)
        q0_pair_sample_tries: int    = 48,
        q0_max_start_goal_dist: float | None = 1.08,
        # 랜덤 시작 위치가 충돌이면 에피소드 카운트 제외 후 홈 복귀
        skip_start_collision: bool   = False,
        # 외부 장애물(테이블/robot2) 충돌 시 에피소드 종료 여부
        # True 이면 외부 하드 충돌 시 에피소드 종료. train 프리셋은 RT1/2/3 모두 False(패널티만).
        terminate_on_ext_coll: bool  = False,
        # True 이면 자기 충돌 하드 시 종료. False면 패널티만 (FK 캡슐 오판으로 몇 스텝 만에 끊김 방지)
        terminate_on_self_coll: bool = True,
        # True 이면 FK 작업공간(x/z 박스) 이탈 시 종료. False면 패널티만 (링크 대표점이 경계에 걸리면 오판 가능)
        terminate_on_ws_coll: bool = True,
        # ── RB3-730ES 설명서 (1.7 특이구역 A, 1.8 가반) + 실기 급정지 완화 ──
        enforce_rb3_manual_limits: bool = True,
        # True: FK로 Area A·730mm 도달을 검사해 Δq를 줄여 TCP가 금지역 안으로 가지 않게 함(패널티만이 아님)
        manual_limits_hard_clip: bool = True,
        singular_zone_radius_m: float = RB3_730ES_AREA_A_RADIUS_M,
        singular_goal_margin_m: float = RB3_730ES_AREA_A_GOAL_MARGIN_M,
        singular_zone_penalty: float = 12.0,
        singular_zone_weight: float = 0.55,
        singular_zone_soft_margin_m: float = 0.05,
        terminate_on_singular_zone: bool = True,
        tcp_payload_mass_kg: float = 0.0,
        tcp_payload_cog_offset_m: float = 0.0,
        payload_violation_penalty: float = 10.0,
        terminate_on_payload_violation: bool = False,
        # dq_max 등이 None(URDF joint.yaml 속도)일 때만 곱함 — 1.0이면 joint.yaml 상한 그대로
        urdf_velocity_use_fraction: float = 0.42,
        # ── 도메인 랜덤화 ─────────────────────────────────────────
        obs_noise_std: float         = 0.0,
        render_mode: str | None      = None,
        seed: int | None             = None,
    ):
        super().__init__()

        self.ros              = ros
        self.step_sleep       = float(step_sleep)
        dq_p, dq_o, ddq_p, ddq_o = rb3_resolve_step_dq_ddq(
            self.step_sleep, dq_max_pos, dq_max_ori, ddq_max_pos, ddq_max_ori
        )
        _use_urdf_caps = (
            dq_max_pos is None and dq_max_ori is None
            and ddq_max_pos is None and ddq_max_ori is None
        )
        if _use_urdf_caps:
            uf = float(np.clip(urdf_velocity_use_fraction, 1e-3, 1.0))
            dq_p *= uf
            dq_o *= uf
            ddq_p *= uf
            ddq_o *= uf
        self.dq_max_pos       = dq_p
        self.dq_max_ori       = dq_o
        self.ddq_max_pos      = ddq_p
        self.ddq_max_ori      = ddq_o
        self._use_urdf_caps   = _use_urdf_caps

        self.adaptive_dq_scale     = bool(adaptive_dq_scale)
        self.adaptive_dq_dist_ref  = float(adaptive_dq_dist_ref)
        self.adaptive_dq_min_scale = float(adaptive_dq_min_scale)
        self.adaptive_dq_max_scale = float(adaptive_dq_max_scale)

        self.tol_pos          = float(tol_pos)
        self.gripper_cylinder_length_m = float(gripper_cylinder_length_m)
        self.gripper_cylinder_radius_m = float(gripper_cylinder_radius_m)
        self.gripper_cylinder_axis_sign = float(gripper_cylinder_axis_sign)
        self.carried_object_length_m = float(carried_object_length_m)
        self.carried_object_radius_m = float(carried_object_radius_m)
        self.carried_object_sag_m = float(max(0.0, carried_object_sag_m))
        self.carried_object_axis_index = int(np.clip(int(carried_object_axis_index), 0, 2))
        self.carried_object_axis_sign = float(carried_object_axis_sign)
        self.max_steps        = int(max_steps)
        self.topk             = int(topk)

        # 보상
        self.progress_weight        = float(progress_weight)
        self.success_bonus          = float(success_bonus)
        self.self_collision_penalty = float(self_collision_penalty)
        self.self_safe_margin       = float(self_safe_margin)
        self.self_safety_weight     = float(self_safety_weight)
        self.self_coll_tol          = float(self_coll_tol)
        self.ext_collision_penalty  = float(ext_collision_penalty)
        self.ext_safety_weight      = float(ext_safety_weight)
        self.ext_coll_tol           = float(ext_coll_tol)
        self.ws_collision_penalty   = float(ws_collision_penalty)
        self.ws_safety_weight       = float(ws_safety_weight)
        self.ws_coll_tol            = float(ws_coll_tol)
        self.tcp_min_z              = float(tcp_min_z)
        self.tcp_floor_terminate_margin = float(tcp_floor_terminate_margin)
        self.tcp_floor_penalty      = float(tcp_floor_penalty)
        self.tcp_floor_margin       = float(tcp_floor_margin)
        self.tcp_floor_weight       = float(tcp_floor_weight)
        self.terminate_on_tcp_floor = bool(terminate_on_tcp_floor)
        self.singularity_weight     = float(singularity_weight)
        self.singularity_mu_soft    = float(singularity_mu_soft)
        self.time_penalty_weight    = float(time_penalty_weight)
        self.action_l2_weight       = float(action_l2_weight)
        self.action_smooth_weight   = float(action_smooth_weight)
        self.ori_progress_weight    = float(ori_progress_weight)
        self.tol_ori                = float(tol_ori)

        # 방향 목표 모드
        assert goal_ori_mode in ("fixed", "random", "moving"), \
            f"goal_ori_mode must be 'fixed'|'random'|'moving', got {goal_ori_mode!r}"
        self.goal_ori_mode           = goal_ori_mode
        self.goal_ori_angle_max      = float(goal_ori_angle_max)
        self.moving_ori_speed_max    = float(moving_ori_speed_max)
        self.moving_ori_accel_max    = float(moving_ori_accel_max)
        self.moving_ori_speed_mean   = float(moving_ori_speed_mean)
        self.moving_ori_speed_std    = float(moving_ori_speed_std)
        self.moving_ori_resample_period = float(moving_ori_resample_period)
        self.moving_ori_noise_std    = float(moving_ori_noise_std)

        # 목표 샘플링
        self.goal_max_tries = int(goal_max_tries)
        assert goal_table in ("both", "table1", "table2")
        self.goal_table     = goal_table
        self.goal_workspace = goal_workspace  # None이면 테이블 기반 샘플링

        assert goal_mode in ("table", "demo7_place")
        self.goal_mode = str(goal_mode)
        off = (
            np.zeros(3, dtype=np.float64)
            if demo7_tcp_goal_offset is None
            else np.asarray(demo7_tcp_goal_offset, dtype=np.float64).reshape(3)
        )
        self.demo7_tcp_goal_offset = off.astype(np.float32)
        sf = str(demo7_place_start_facing).lower().strip()
        if sf not in ("table1", "table2"):
            raise ValueError("demo7_place_start_facing must be 'table1' or 'table2'")
        self.demo7_place_start_facing = sf

        # demo7_place G1/G2 및 스텝용 원추 축 — ``demo7_place_q0`` 보다 먼저 (시작 IK는 _goal_g1 FK 사용)
        self._goal_g1 = np.zeros(3, dtype=np.float32)
        self._goal_g2 = np.zeros(3, dtype=np.float32)
        self._goal_R_g1 = np.eye(3, dtype=np.float32)
        self._goal_R_g2 = np.eye(3, dtype=np.float32)
        self._demo7_step_tool_z_cone_deg = 0.0
        self._demo7_tool_z_center_unit = np.zeros(3, dtype=np.float64)
        self._demo7_forbid_tool_z_sky = False
        self._demo7_tool_z_sky_up_unit = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        self._demo7_tool_z_max_sky_dot = 0.0
        self._demo7_tool_z_relax_radius_m = float(max(0.0, demo7_tool_z_relax_radius_m))
        self._demo7_tool_z_relax_center_unit: np.ndarray | None = None
        self._demo7_tool_z_relax_cone_deg = (
            None
            if demo7_tool_z_relax_cone_deg is None
            else float(max(0.0, demo7_tool_z_relax_cone_deg))
        )
        self._demo7_tool_z_relax_max_sky_dot = (
            None
            if demo7_tool_z_relax_max_sky_dot is None
            else float(demo7_tool_z_relax_max_sky_dot)
        )
        if self.goal_mode == "demo7_place":
            from .demo7_place_goals import (
                DEFAULT_TOOL_Z_CENTER_FK,
                build_demo7_place_tcp_goals,
            )

            self._demo7_forbid_tool_z_sky = bool(demo7_forbid_tool_z_sky)
            if demo7_tool_z_sky_up_axis_fk is None:
                su = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            else:
                su = np.asarray(demo7_tool_z_sky_up_axis_fk, dtype=np.float64).reshape(3)
            sn = float(np.linalg.norm(su))
            self._demo7_tool_z_sky_up_unit = (su / max(sn, 1e-12)).astype(np.float64)
            self._demo7_tool_z_max_sky_dot = float(demo7_tool_z_max_sky_dot)

            cone_deg = demo7_goal_tool_z_cone_deg
            if cone_deg is None:
                cone_deg = 45.0
            cone_arg = None if float(cone_deg) <= 0.0 else float(cone_deg)
            ctr_fk = (
                None
                if demo7_goal_tool_z_center_fk is None
                else np.asarray(demo7_goal_tool_z_center_fk, dtype=np.float64).reshape(3)
            )
            g1p, g2p, g1R, g2R = build_demo7_place_tcp_goals(
                tool_z_cone_deg=cone_arg,
                tool_z_center_fk=ctr_fk,
                forbid_tool_z_sky=self._demo7_forbid_tool_z_sky,
                tool_z_sky_up_axis_fk=self._demo7_tool_z_sky_up_unit,
                tool_z_max_sky_dot=self._demo7_tool_z_max_sky_dot,
            )
            self._goal_g1 = (g1p.astype(np.float64) + off).astype(np.float32)
            self._goal_g2 = (g2p.astype(np.float64) + off).astype(np.float32)
            self._goal_R_g1 = g1R.astype(np.float32)
            self._goal_R_g2 = g2R.astype(np.float32)
            self._demo7_step_tool_z_cone_deg = float(cone_arg) if cone_arg is not None else 0.0
            cvec = DEFAULT_TOOL_Z_CENTER_FK if ctr_fk is None else ctr_fk
            cn = float(np.linalg.norm(cvec))
            self._demo7_tool_z_center_unit = (cvec / max(cn, 1e-12)).astype(np.float64)
            if demo7_tool_z_relax_center_fk is not None:
                rvec = np.asarray(demo7_tool_z_relax_center_fk, dtype=np.float64).reshape(3)
                rn = float(np.linalg.norm(rvec))
                self._demo7_tool_z_relax_center_unit = (
                    rvec / max(rn, 1e-12)
                ).astype(np.float64)

        if demo7_place_q0 is not None:
            self.demo7_place_q0 = np.asarray(demo7_place_q0, dtype=np.float32).reshape(6).copy()
        elif (
            self.goal_mode == "demo7_place"
            and bool(demo7_place_use_recorded_joint_start)
        ):
            from .demo7_place_goals import demo7_place_episode_start_q_at_g1

            q0r = demo7_place_episode_start_q_at_g1(
                g1_fk=self._goal_g1.astype(np.float64),
                facing=self.demo7_place_start_facing,
                ext_clearance_m=float(q0_ext_clearance),
                self_min_clearance_m=max(
                    float(q0_safe_threshold), float(q0_self_min_clearance)
                ),
                gripper_length_m=self.gripper_cylinder_length_m,
                gripper_radius_m=self.gripper_cylinder_radius_m,
                gripper_axis_sign=self.gripper_cylinder_axis_sign,
                carried_length_m=self.carried_object_length_m,
                carried_radius_m=self.carried_object_radius_m,
                carried_sag_m=self.carried_object_sag_m,
                carried_axis_index=self.carried_object_axis_index,
                carried_axis_sign=self.carried_object_axis_sign,
                max_tool_z_up_dot=self._demo7_tool_z_max_sky_dot,
            )
            self.demo7_place_q0 = np.clip(
                q0r, JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1]
            ).astype(np.float32)
        else:
            self.demo7_place_q0 = None
        self.demo7_place_start_at_g1 = bool(demo7_place_start_at_g1)
        self.demo7_place_use_recorded_joint_start = bool(demo7_place_use_recorded_joint_start)
        self.demo7_success_time_bonus_scale = float(demo7_success_time_bonus_scale)
        self.demo7_dist_shaping_weight = float(demo7_dist_shaping_weight)
        self.demo7_use_safe_region = bool(demo7_use_safe_region)
        self.demo7_safe_side_x_min = float(demo7_safe_side_x_min)
        self.demo7_safe_y_max = float(demo7_safe_y_max)
        self.demo7_safe_z_min = float(demo7_safe_z_min)
        self.demo7_safe_robot2_clearance_m = float(demo7_safe_robot2_clearance_m)
        self.demo7_safe_region_bonus = float(demo7_safe_region_bonus)
        self.demo7_safe_final_progress_weight = float(demo7_safe_final_progress_weight)
        self.demo7_base_heading_weight = float(demo7_base_heading_weight)
        self.demo7_base_heading_penalty_weight = float(demo7_base_heading_penalty_weight)
        self.demo7_base_turn_weight = float(demo7_base_turn_weight)
        self.demo7_base_turn_penalty_weight = float(demo7_base_turn_penalty_weight)
        self.demo7_base_turn_direction = 1.0 if float(demo7_base_turn_direction) >= 0.0 else -1.0
        self.demo7_base_turn_target_rad = float(np.radians(max(1.0, demo7_base_turn_target_deg)))
        self.demo7_base_turn_phase_until_rad = float(
            np.radians(max(1.0, demo7_base_turn_phase_until_deg))
        )
        self.demo7_base_turn_phase_bonus = float(demo7_base_turn_phase_bonus)
        self.demo7_base_turn_goal_progress_start_rad = float(
            np.radians(max(0.0, demo7_base_turn_goal_progress_start_deg))
        )
        self.demo7_base_turn_goal_progress_weight = float(demo7_base_turn_goal_progress_weight)
        self.demo7_base_turn_action_bias = float(np.clip(demo7_base_turn_action_bias, 0.0, 1.0))
        self.demo7_base_turn_drive_min_robot2_clearance_m = float(
            max(0.0, demo7_base_turn_drive_min_robot2_clearance_m)
        )
        self.demo7_sector_exit_bonus = float(demo7_sector_exit_bonus)
        self.demo7_robot2_clearance_margin_m = float(demo7_robot2_clearance_margin_m)
        self.demo7_robot2_clearance_weight = float(demo7_robot2_clearance_weight)
        self.demo7_final_progress_multiplier = float(demo7_final_progress_multiplier)
        self.demo7_final_xy_progress_multiplier = float(demo7_final_xy_progress_multiplier)
        self.demo7_final_x_progress_multiplier = float(demo7_final_x_progress_multiplier)
        self.demo7_final_y_progress_multiplier = float(demo7_final_y_progress_multiplier)
        self.demo7_final_z_progress_multiplier = float(demo7_final_z_progress_multiplier)
        self.demo7_final_near_bonus_radius_m = float(demo7_final_near_bonus_radius_m)
        self.demo7_final_near_bonus = float(demo7_final_near_bonus)
        self.demo7_carried_axis_align_weight = float(max(0.0, demo7_carried_axis_align_weight))
        self.demo7_carried_axis_align_radius_m = float(
            max(1e-6, demo7_carried_axis_align_radius_m)
        )
        self.demo7_carried_axis_success_dot = float(
            np.clip(demo7_carried_axis_success_dot, 0.0, 1.0)
        )
        self.demo7_endpoint_align_weight = float(max(0.0, demo7_endpoint_align_weight))
        self.demo7_endpoint_success_tol_m = float(max(1e-6, demo7_endpoint_success_tol_m))
        self.demo7_wrist3_dq_scale = float(np.clip(demo7_wrist3_dq_scale, 0.0, 1.0))
        self.demo7_wrist3_step_weight = float(max(0.0, demo7_wrist3_step_weight))
        self.demo7_wrist3_deviation_weight = float(max(0.0, demo7_wrist3_deviation_weight))
        self.demo7_elbow_q3_max_rad = (
            None if demo7_elbow_q3_max_rad is None else float(demo7_elbow_q3_max_rad)
        )
        self.demo7_forbid_task_xy_sector = bool(demo7_forbid_task_xy_sector)
        self.demo7_forbid_sector_x_min = float(demo7_forbid_sector_x_min)
        self.demo7_forbid_sector_y_min = float(demo7_forbid_sector_y_min)
        self.demo7_forbid_start_clock_sector = bool(demo7_forbid_start_clock_sector)
        self.demo7_forbid_start_sector_grace_m = float(demo7_forbid_start_sector_grace_m)
        self.demo7_forbid_start_robot2_gap = bool(demo7_forbid_start_robot2_gap)
        self.demo7_forbid_gap_start_margin_m = float(demo7_forbid_gap_start_margin_m)
        self.demo7_forbid_gap_robot2_margin_m = float(demo7_forbid_gap_robot2_margin_m)
        self.demo7_forbid_sector_penalty = float(demo7_forbid_sector_penalty)

        # 커리큘럼
        self.y_delta_start      = float(y_delta_start)
        self.y_delta_end        = float(y_delta_end)
        self.z_min_start        = float(z_min_start)
        self.z_min_end          = float(z_min_end)
        self.curriculum_episodes= int(curriculum_episodes)
        self.sr_window          = int(sr_window)
        self.sr_advance_thresh  = float(sr_advance_thresh)
        self.sr_min_episodes    = int(sr_min_episodes)

        # 초기 자세
        self.randomize_start    = bool(randomize_start)
        self.q0_safe_threshold  = float(q0_safe_threshold)
        self.q0_move_duration   = float(q0_move_duration)
        self.q0_sample_tries    = int(q0_sample_tries)
        self.q0_ext_clearance   = float(q0_ext_clearance)
        self.q0_self_min_clearance = float(q0_self_min_clearance)
        self.q0_min_manipulability = float(q0_min_manipulability)
        self.q0_require_task_tcp_box = bool(q0_require_task_tcp_box)
        self.q0_pair_sample_tries = int(max(1, q0_pair_sample_tries))
        self.q0_max_start_goal_dist = (
            None if q0_max_start_goal_dist is None else float(q0_max_start_goal_dist)
        )
        self.skip_start_collision     = bool(skip_start_collision)
        self.terminate_on_ext_coll    = bool(terminate_on_ext_coll)
        self.terminate_on_self_coll   = bool(terminate_on_self_coll)
        self.terminate_on_ws_coll     = bool(terminate_on_ws_coll)

        self.enforce_rb3_manual_limits = bool(enforce_rb3_manual_limits)
        self.manual_limits_hard_clip   = bool(manual_limits_hard_clip)
        self.singular_zone_radius_m   = float(singular_zone_radius_m)
        self.singular_goal_margin_m    = float(singular_goal_margin_m)
        self.singular_zone_penalty     = float(singular_zone_penalty)
        self.singular_zone_weight      = float(singular_zone_weight)
        self.singular_zone_soft_margin_m = float(singular_zone_soft_margin_m)
        self.terminate_on_singular_zone = bool(terminate_on_singular_zone)
        self.tcp_payload_mass_kg       = float(tcp_payload_mass_kg)
        self.tcp_payload_cog_offset_m  = float(tcp_payload_cog_offset_m)
        self.payload_violation_penalty = float(payload_violation_penalty)
        self.terminate_on_payload_violation = bool(terminate_on_payload_violation)
        self.urdf_velocity_use_fraction = float(urdf_velocity_use_fraction)

        # 도메인 랜덤화
        self.obs_noise_std = float(obs_noise_std)
        self.render_mode   = render_mode

        # ── 방향 목표: HOME_Q 자세의 TCP 방향을 기본 목표로 사용 ──────
        # 테이블 위 자연스러운 도달 자세(팔을 앞으로 뻗은 상태)를 기준으로
        # 방향 오차를 최소화하는 방향으로 학습함.
        T_home, _, _, _ = fk_full(HOME_Q)
        self._default_goal_R: np.ndarray = T_home[:3, :3].astype(np.float32)
        self._goal_R: np.ndarray         = self._default_goal_R.copy()

        # moving 모드: 방향 목표 동역학 상태
        self._w_goal_R: np.ndarray       = np.zeros(3, dtype=float)  # 현재 각속도
        self._w_goal_R_des: np.ndarray   = np.zeros(3, dtype=float)  # 목표 각속도
        self._t_ori_resample: float      = 0.0                       # 재샘플 타이머

        # ── 내부 상태 ─────────────────────────────────────────────
        self.rng          = np.random.default_rng(seed)
        self._q           = np.zeros(6, dtype=np.float32)
        self._goal        = np.zeros(3, dtype=np.float32)
        self._tcp         = np.zeros(3, dtype=np.float32)
        self._tcp_R       = np.eye(3, dtype=np.float32)   # TCP 회전 행렬 (FK)
        self._prev_dist   = 1.0
        self._prev_ori_err= np.pi   # 이전 스텝 방향 오차 [rad]
        self._demo7_phase = "final"
        self._demo7_prev_safe_score = 0.0
        self._demo7_prev_base_heading_err = 0.0
        self._demo7_start_base_q = 0.0
        self._demo7_start_wrist3_q = 0.0
        self._demo7_prev_base_turn_progress = 0.0
        self._demo7_prev_sector_exit_score = 0.0
        self._demo7_prev_final_x_abs = 0.0
        self._demo7_prev_final_y_abs = 0.0
        self._demo7_prev_final_xy_dist = 0.0
        self._demo7_prev_final_z_abs = 0.0
        self._demo7_prev_final_near_score = 0.0
        self._demo7_prev_endpoint_dist = 0.0
        self._demo7_start_task_pos = np.full(3, np.nan, dtype=np.float64)
        self._demo7_start_axis12_unit = np.full(2, np.nan, dtype=np.float64)
        self._demo7_start_axis3_unit = np.full(2, np.nan, dtype=np.float64)
        self._step_count  = 0
        self._dq_prev     = np.zeros(6, dtype=np.float32)  # 이전 Δq [rad]: smooth clamp용
        self._ep_count    = 0   # 총 에피소드 수
        self._sr_buf      = deque(maxlen=self.sr_window)  # 성공 기록
        self._curr_phase  = 0   # 0=초반, 1=중간, 2=최종

        # ── Gym spaces ────────────────────────────────────────────
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(6,), dtype=np.float32
        )
        obs_low  = np.full(self.OBS_DIM, -np.inf, dtype=np.float32)
        obs_high = np.full(self.OBS_DIM,  np.inf, dtype=np.float32)
        self.observation_space = spaces.Box(obs_low, obs_high, dtype=np.float32)

    # ── 커리큘럼 파라미터 ─────────────────────────────────────────────

    def _curr_params(self) -> dict:
        """현재 에피소드 수 / SR에 따른 커리큘럼 파라미터 반환."""
        # 선형 진행: 0~curriculum_episodes
        t = min(1.0, self._ep_count / max(self.curriculum_episodes, 1))
        y_delta = self.y_delta_start + t * (self.y_delta_end - self.y_delta_start)
        z_min   = self.z_min_start   + t * (self.z_min_end   - self.z_min_start)
        return {"y_delta": y_delta, "z_min": z_min}

    # ── 목표 샘플링 ───────────────────────────────────────────────────

    def _sample_table_goal(self, rng_idx: int, cp: dict) -> np.ndarray | None:
        """테이블 rng_idx(0=table1, 1=table2) 위 목표 샘플링.

        커리큘럼 파라미터 cp를 반영해 어려운 위치는 나중에 노출.
        도달 가능성 검증 후 반환, 실패 시 None.
        """
        if rng_idx == 0:
            spec = TABLE1_GOAL
            y_lo =  spec["y"][0]
            y_hi = min(spec["y"][0] + cp["y_delta"], spec["y"][1])
        else:
            spec = TABLE2_GOAL
            y_lo = max(spec["y"][1] - cp["y_delta"], spec["y"][0])
            y_hi =  spec["y"][1]

        z_lo = max(cp["z_min"], spec["z"][0])
        z_hi = spec["z"][1]

        for _ in range(self.goal_max_tries):
            x = self.rng.uniform(*spec["x"])
            y = self.rng.uniform(y_lo, y_hi)
            z = self.rng.uniform(z_lo, z_hi)
            g = np.array([x, y, z], dtype=np.float32)
            if _reachable(g, tol=0.08):
                return g
        return None

    def _sample_workspace_goal(self) -> np.ndarray | None:
        """goal_workspace 박스 안에서 도달 가능한 목표를 랜덤 샘플링.

        goal_workspace = {"x": (lo, hi), "y": (lo, hi), "z": (lo, hi)}
        조건:
          - _reachable() 통과 (IK 해 존재)
          - ROBOT2 AABB 내부 제외 (목표가 로봇2 몸통 안이면 의미 없음)
        실패 시 None 반환.
        """
        ws = self.goal_workspace
        for _ in range(self.goal_max_tries):
            x = self.rng.uniform(*ws["x"])
            y = self.rng.uniform(*ws["y"])
            z = self.rng.uniform(*ws["z"])
            g = np.array([x, y, z], dtype=np.float32)
            # ROBOT2 AABB 내부 목표 제외 (여유 0.03m 추가)
            margin = 0.03
            if (ROBOT2_MIN[0] - margin <= g[0] <= ROBOT2_MAX[0] + margin and
                    ROBOT2_MIN[1] - margin <= g[1] <= ROBOT2_MAX[1] + margin and
                    ROBOT2_MIN[2] - margin <= g[2] <= ROBOT2_MAX[2] + margin):
                continue
            # tol=0.12: 테이블 위 근처(낮은 z) 자세도 허용
            if _reachable(g, tol=0.12):
                return g
        return None

    def _sample_goal(self) -> np.ndarray:
        """목표 위치 샘플링.

        goal_workspace 지정 시 → 워크스페이스 박스에서 직접 샘플 (RT3 등).
        미지정 시 → 테이블 기반 커리큘럼 샘플.
        """
        # ── 워크스페이스 직접 샘플링 (테이블 기반 X) ──────────────────
        if self.goal_workspace is not None:
            g = self._sample_workspace_goal()
            if g is not None:
                return g
            # 폴백
            return np.array([0.0, -0.52, 0.35], dtype=np.float32)

        # ── 테이블 기반 커리큘럼 샘플링 ───────────────────────────────
        cp = self._curr_params()

        if self.goal_table == "table1":
            tables = [0]
        elif self.goal_table == "table2":
            tables = [1]
        else:
            tables = [0, 1]

        self.rng.shuffle(tables)
        for t in tables:
            g = self._sample_table_goal(t, cp)
            if g is not None:
                return g

        # 폴백: 고정 후보 중 _reachable 통과한 점만 사용
        fallbacks = (
            np.array([0.0, -0.52, 0.35], dtype=np.float32),
            np.array([0.0, 0.50, 0.35], dtype=np.float32),
            np.array([0.15, -0.50, 0.30], dtype=np.float32),
        )
        for fb in fallbacks:
            if _reachable(fb, tol=0.08):
                return fb
        return fallbacks[0]

    # ── 방향 목표 샘플링 / 동역학 ────────────────────────────────────

    def _sample_goal_R(self) -> np.ndarray:
        """에피소드 시작 시 방향 목표 회전행렬을 반환.

        fixed  : HOME_Q TCP 방향 고정
        random : HOME_Q 방향 기준 임의 축·각도(≤ goal_ori_angle_max) 회전 적용
        moving : 초기 방향을 random과 동일하게 샘플링 (이후 step에서 움직임)
        """
        if self.goal_ori_mode == "fixed":
            return self._default_goal_R.copy()

        # random / moving: 임의 축 × 임의 각도로 HOME_Q 방향을 회전
        axis = self.rng.standard_normal(3)
        norm = float(np.linalg.norm(axis))
        if norm < 1e-12:
            axis = np.array([1.0, 0.0, 0.0])
        else:
            axis /= norm
        angle = self.rng.uniform(0.0, self.goal_ori_angle_max)
        dR = _so3_rotvec_to_R(axis * angle)
        R = dR @ self._default_goal_R.astype(float)
        return _so3_project(R).astype(np.float32)

    def _sample_w_goal_des(self) -> np.ndarray:
        """moving 모드: 목표 각속도 방향·크기를 샘플링."""
        axis = self.rng.standard_normal(3)
        norm = float(np.linalg.norm(axis))
        if norm < 1e-12:
            axis = np.array([1.0, 0.0, 0.0])
        else:
            axis /= norm
        speed = abs(float(self.rng.normal(self.moving_ori_speed_mean, self.moving_ori_speed_std)))
        speed = min(speed, self.moving_ori_speed_max)
        return (axis * speed).astype(float)

    def _step_goal_orientation(self, dt: float) -> None:
        """moving 모드에서 에피소드 중 방향 목표를 부드럽게 갱신.

        reference: target_obstacle_6dof_v2.py _step_target_orientation()
        """
        if self.goal_ori_mode != "moving":
            return

        self._t_ori_resample += dt
        if self._t_ori_resample >= self.moving_ori_resample_period:
            self._w_goal_R_des = self._sample_w_goal_des()
            self._t_ori_resample = 0.0

        # 각가속도: 목표 각속도 추종 + 노이즈
        alpha = (self._w_goal_R_des - self._w_goal_R) / max(dt, 1e-6)
        alpha += self.rng.standard_normal(3) * self.moving_ori_noise_std
        alpha = _so3_clip_norm(alpha, self.moving_ori_accel_max)

        self._w_goal_R = _so3_clip_norm(
            self._w_goal_R + alpha * dt, self.moving_ori_speed_max
        )

        dR = _so3_rotvec_to_R(self._w_goal_R * dt)
        self._goal_R = _so3_project(dR @ self._goal_R.astype(float)).astype(np.float32)

    # ── FK 유틸 ───────────────────────────────────────────────────────

    def _fk(self, q: np.ndarray):
        """FK 계산 → (tcp_pos, tcp_R, joints, link_pts, link_radii).

        tcp_R: (3,3) TCP 회전 행렬 (방향 오차 계산용)
        """
        T07, joints, _, _ = fk_full(q)
        tcp      = T07[:3, 3].astype(np.float32)
        tcp_R    = T07[:3, :3].astype(np.float32)
        lpts, lradii = link_collision_points(joints)
        return tcp, tcp_R, joints, lpts, lradii

    def _tcp_goal_distance_m(
        self, goal: np.ndarray, tcp: np.ndarray, tcp_R: np.ndarray
    ) -> float:
        """목표 FK 점 ~ task point 거리 [m].

        PLACE는 TCP 아래 그리퍼 끝에서 웨더스트립 중심을 잡으므로, TCP가 아니라
        웨더스트립 중심점의 순수 거리를 도달 기준으로 둔다.
        """
        if self.goal_mode == "demo7_place" and self.gripper_cylinder_length_m > 1e-12:
            g = np.asarray(goal, dtype=np.float64).reshape(3)
            t = self._task_position(tcp, tcp_R).astype(np.float64).reshape(3)
            return float(np.linalg.norm(g - t))
        return _tcp_goal_dist_with_gripper_cylinder(
            goal,
            tcp,
            tcp_R,
            length_m=self.gripper_cylinder_length_m,
            radius_m=self.gripper_cylinder_radius_m,
            axis_sign=self.gripper_cylinder_axis_sign,
        )

    def _gripper_axis_unit(self, tcp_R: np.ndarray) -> np.ndarray:
        """TCP 기준 그리퍼가 뻗는 단위축(FK 좌표)."""
        R = np.asarray(tcp_R, dtype=np.float64).reshape(3, 3)
        z = R[:, 2].reshape(3)
        z = z / max(float(np.linalg.norm(z)), 1e-12)
        return (float(self.gripper_cylinder_axis_sign) * z).astype(np.float64)

    def _task_position(self, tcp: np.ndarray, tcp_R: np.ndarray) -> np.ndarray:
        """학습 위치 기준점. PLACE는 TCP 아래 그리퍼 끝(웨더스트립 중심), 그 외는 TCP."""
        t = np.asarray(tcp, dtype=np.float64).reshape(3)
        if self.goal_mode != "demo7_place" or self.gripper_cylinder_length_m <= 1e-12:
            return t.astype(np.float32)
        tip = t + self._gripper_axis_unit(tcp_R) * float(self.gripper_cylinder_length_m)
        return tip.astype(np.float32)

    def _carried_axis_x_align(self, tcp_R: np.ndarray) -> float:
        """웨더스트립 축과 FK X축의 정렬도. 양끝 대칭이므로 ±X 모두 1로 본다."""
        R = np.asarray(tcp_R, dtype=np.float64).reshape(3, 3)
        idx = int(np.clip(int(self.carried_object_axis_index), 0, 2))
        axis = R[:, idx].astype(np.float64).reshape(3)
        axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
        axis *= float(self.carried_object_axis_sign)
        return abs(float(axis[0]))

    def _carried_endpoint_points(
        self, tcp: np.ndarray, tcp_R: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """처진 웨더스트립 양끝 중심점 2개와 각각의 목표점."""
        center = self._task_position(tcp, tcp_R).astype(np.float64)
        R = np.asarray(tcp_R, dtype=np.float64).reshape(3, 3)
        idx = int(np.clip(int(self.carried_object_axis_index), 0, 2))
        axis = R[:, idx].astype(np.float64).reshape(3)
        axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
        axis *= float(self.carried_object_axis_sign)
        half = 0.5 * float(self.carried_object_length_m)
        down = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        sag = float(self.carried_object_sag_m)
        endpoints = np.asarray(
            [
                center - axis * half + down * sag,
                center + axis * half + down * sag,
            ],
            dtype=np.float64,
        )
        y_mid = 0.5 * (float(Y4_025_MIN[1]) + float(Y4_025_MAX[1]))
        z_top = max(float(Y4_025_MAX[2]), float(Y4_075_MAX[2]))
        z_target = z_top + float(self.carried_object_radius_m) + 0.002
        targets = np.asarray(
            [
                [float(Y4_025_MAX[0]), y_mid, z_target],
                [float(Y4_075_MIN[0]), y_mid, z_target],
            ],
            dtype=np.float64,
        )
        return endpoints, targets

    def _demo7_endpoint_pair_dist(self, tcp: np.ndarray, tcp_R: np.ndarray) -> float:
        """양끝이 두 Y지그 안쪽 edge 목표점에 맞는 평균 거리. 좌우 뒤집힘은 허용."""
        if self.goal_mode != "demo7_place" or self.carried_object_length_m <= 1e-12:
            return 0.0
        endpoints, targets = self._carried_endpoint_points(tcp, tcp_R)
        d_same = 0.5 * (
            float(np.linalg.norm(endpoints[0] - targets[0]))
            + float(np.linalg.norm(endpoints[1] - targets[1]))
        )
        d_swap = 0.5 * (
            float(np.linalg.norm(endpoints[0] - targets[1]))
            + float(np.linalg.norm(endpoints[1] - targets[0]))
        )
        return min(d_same, d_swap)

    def _demo7_endpoint_error_vector(self, tcp: np.ndarray, tcp_R: np.ndarray) -> np.ndarray:
        """양끝 목표 대비 오차 6D. 더 가까운 좌우 매칭을 사용한다."""
        if self.goal_mode != "demo7_place" or self.carried_object_length_m <= 1e-12:
            return np.zeros(6, dtype=np.float32)
        endpoints, targets = self._carried_endpoint_points(tcp, tcp_R)
        same = np.concatenate([targets[0] - endpoints[0], targets[1] - endpoints[1]])
        swap = np.concatenate([targets[1] - endpoints[0], targets[0] - endpoints[1]])
        if float(np.dot(swap, swap)) < float(np.dot(same, same)):
            return swap.astype(np.float32)
        return same.astype(np.float32)

    def _task_position_from_T(self, T: np.ndarray) -> np.ndarray:
        T = np.asarray(T, dtype=np.float64).reshape(4, 4)
        return self._task_position(T[:3, 3], T[:3, :3])

    def _demo7_tcp_target_for_task_goal(
        self, goal: np.ndarray, goal_R: np.ndarray
    ) -> np.ndarray:
        """그리퍼 끝이 goal에 오도록 필요한 TCP 위치."""
        g = np.asarray(goal, dtype=np.float64).reshape(3)
        if self.gripper_cylinder_length_m <= 1e-12:
            return g.astype(np.float32)
        R = np.asarray(goal_R, dtype=np.float64).reshape(3, 3)
        axis = R[:, 2]
        axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
        tcp = g - float(self.gripper_cylinder_axis_sign) * axis * float(
            self.gripper_cylinder_length_m
        )
        return tcp.astype(np.float32)

    def _carried_collision_points(
        self, tcp: np.ndarray, tcp_R: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """TCP에 고정된 그리퍼와, 중앙을 잡아 양끝이 처지는 40cm 웨더스트립 대표 구들."""
        pts: list[np.ndarray] = []
        radii: list[float] = []
        t = np.asarray(tcp, dtype=np.float64).reshape(3)
        R = np.asarray(tcp_R, dtype=np.float64).reshape(3, 3)

        if self.gripper_cylinder_length_m > 1e-12 and self.gripper_cylinder_radius_m > 1e-12:
            g_axis = self._gripper_axis_unit(R)
            for frac in (0.5, 1.0):
                pts.append(t + g_axis * float(self.gripper_cylinder_length_m) * frac)
                radii.append(float(self.gripper_cylinder_radius_m))

        if self.carried_object_length_m > 1e-12 and self.carried_object_radius_m > 1e-12:
            tip = self._task_position(t, R).astype(np.float64)
            obj_axis = R[:, self.carried_object_axis_index].astype(np.float64).reshape(3)
            obj_axis = obj_axis / max(float(np.linalg.norm(obj_axis)), 1e-12)
            obj_axis *= float(self.carried_object_axis_sign)
            half = 0.5 * float(self.carried_object_length_m)
            sag = float(self.carried_object_sag_m)
            down_fk = np.array([0.0, 0.0, -1.0], dtype=np.float64)
            for s in np.linspace(-half, half, 9):
                if abs(float(s)) < 1e-9:
                    continue
                sag_m = sag * (abs(float(s)) / max(half, 1e-12)) ** 2
                pts.append(tip + obj_axis * float(s) + down_fk * sag_m)
                radii.append(float(self.carried_object_radius_m))

        if not pts:
            return (
                np.zeros((0, 3), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
            )
        return np.asarray(pts, dtype=np.float32), np.asarray(radii, dtype=np.float32)

    def _collision_geometry(
        self,
        tcp: np.ndarray,
        tcp_R: np.ndarray,
        lpts: np.ndarray,
        lradii: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """로봇 링크 대표점에 그리퍼/웨더스트립 대표점을 붙인 충돌 geometry."""
        cpts, cradii = self._carried_collision_points(tcp, tcp_R)
        if len(cpts) == 0:
            return lpts, lradii
        return (
            np.concatenate([lpts.astype(np.float32), cpts], axis=0),
            np.concatenate([lradii.astype(np.float32), cradii], axis=0),
        )

    def _demo7_safe_region_score(self, task_pos: np.ndarray, d_robot2: float) -> float:
        """고정 waypoint 대신 높이/robot2 clearance 확보 정도(0~2)를 평가.

        TABLE1 쪽 G2는 +Y에 있으므로 safe 단계에서 x/y 방향을 강제하면
        초록 공 쪽으로 돌아가는 행동이 보상상 손해가 된다.
        """
        p = np.asarray(task_pos, dtype=np.float64).reshape(3)
        sz = float(np.clip(p[2] / max(self.demo7_safe_z_min, 1e-6), 0.0, 1.0))
        sc = float(
            np.clip(
                float(d_robot2) / max(self.demo7_safe_robot2_clearance_m, 1e-6),
                -1.0,
                1.0,
            )
        )
        forbid = 1.0 if self._demo7_task_xy_in_forbidden_sector(p) else 0.0
        return sz + sc - forbid

    def _demo7_safe_region_reached(self, task_pos: np.ndarray, d_robot2: float) -> bool:
        p = np.asarray(task_pos, dtype=np.float64).reshape(3)
        return (
            p[2] >= self.demo7_safe_z_min
            and float(d_robot2) >= self.demo7_safe_robot2_clearance_m
            and not self._demo7_task_xy_in_forbidden_sector(p)
        )

    def _demo7_base_heading_error(self, task_pos: np.ndarray, goal: np.ndarray) -> float:
        """link0 기준 task XY 방위가 goal XY 방위와 이루는 최소 각 [rad]."""
        p = np.asarray(task_pos, dtype=np.float64).reshape(3)[:2]
        g = np.asarray(goal, dtype=np.float64).reshape(3)[:2]
        if float(np.linalg.norm(p)) < 1e-6 or float(np.linalg.norm(g)) < 1e-6:
            return 0.0
        ap = float(np.arctan2(p[1], p[0]))
        ag = float(np.arctan2(g[1], g[0]))
        return float(abs(np.arctan2(np.sin(ag - ap), np.cos(ag - ap))))

    @staticmethod
    def _angle_abs_err(a: float, b: float) -> float:
        """두 관절각의 wrap-aware 절대 오차 [rad]."""
        return float(abs(np.arctan2(np.sin(float(b) - float(a)), np.cos(float(b) - float(a)))))

    @staticmethod
    def _wrap_angle(a: float) -> float:
        return float(np.arctan2(np.sin(float(a)), np.cos(float(a))))

    def _demo7_base_turn_progress(self, q_base: float) -> float:
        """시작 base에서 지정 방향으로 회전한 진행량 [0, target]."""
        # base joint는 실제 관절 증가량으로 본다. wrap-aware 각도 오차를 쓰면 +180도가
        # -180도로 접혀 TABLE1 쪽 끝 구간 보상이 끊긴다.
        delta = float(q_base) - float(self._demo7_start_base_q)
        directed = self.demo7_base_turn_direction * delta
        return float(np.clip(directed, 0.0, self.demo7_base_turn_target_rad))

    def _demo7_final_near_score(self, dist: float) -> float:
        """G2 근접도 [0,1]. 보상은 상태값이 아니라 이전 대비 증가분만 준다."""
        if (
            self.demo7_final_near_bonus <= 0.0
            or self.demo7_final_near_bonus_radius_m <= 1e-6
        ):
            return 0.0
        return float(
            np.clip(
                1.0 - float(dist) / self.demo7_final_near_bonus_radius_m,
                0.0,
                1.0,
            )
        )

    def _demo7_sector_exit_score(self, task_pos: np.ndarray) -> float:
        """시작 12시 축 기준 왼쪽으로 빠져나간 정도."""
        p = np.asarray(task_pos, dtype=np.float64).reshape(3)
        start = np.asarray(self._demo7_start_task_pos, dtype=np.float64).reshape(3)
        a3 = np.asarray(self._demo7_start_axis3_unit, dtype=np.float64).reshape(2)
        if not (np.all(np.isfinite(start[:2])) and np.all(np.isfinite(a3))):
            return 0.0
        left_m = -float(np.dot(p[:2] - start[:2], a3))
        return float(np.clip(left_m / 0.18, -1.0, 1.0))

    def _demo7_sector_exit_reached(self, task_pos: np.ndarray) -> bool:
        p = np.asarray(task_pos, dtype=np.float64).reshape(3)
        start = np.asarray(self._demo7_start_task_pos, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(start[:2])):
            return False
        return (
            float(np.linalg.norm(p[:2] - start[:2]))
            > max(0.0, self.demo7_forbid_start_sector_grace_m)
            and not self._demo7_task_xy_in_forbidden_start_clock_sector(p)
        )

    def _demo7_task_xy_in_forbidden_sector(self, task_pos: np.ndarray) -> bool:
        p = np.asarray(task_pos, dtype=np.float64).reshape(3)
        if self.demo7_forbid_task_xy_sector and (
            p[0] >= self.demo7_forbid_sector_x_min
            and p[1] >= self.demo7_forbid_sector_y_min
        ):
            return True
        # 시작 clock sector는 sector_exit를 강제하는 용도다. 이후 base를 크게 돌 때까지
        # 계속 hard-ban하면 q0 회전이 경계에서 멈춘다.
        if (
            self._demo7_phase == "sector_exit"
            and self._demo7_task_xy_in_forbidden_start_clock_sector(p)
        ):
            return True
        return self._demo7_task_xy_in_forbidden_start_robot2_gap(p)

    def _demo7_task_xy_in_forbidden_start_clock_sector(self, task_pos: np.ndarray) -> bool:
        if not self.demo7_forbid_start_clock_sector:
            return False
        p = np.asarray(task_pos, dtype=np.float64).reshape(3)
        start = np.asarray(self._demo7_start_task_pos, dtype=np.float64).reshape(3)
        a12 = np.asarray(self._demo7_start_axis12_unit, dtype=np.float64).reshape(2)
        a3 = np.asarray(self._demo7_start_axis3_unit, dtype=np.float64).reshape(2)
        if not (
            np.all(np.isfinite(start[:2]))
            and np.all(np.isfinite(a12))
            and np.all(np.isfinite(a3))
        ):
            return False
        if float(np.linalg.norm(p[:2] - start[:2])) <= max(
            0.0, self.demo7_forbid_start_sector_grace_m
        ):
            return False
        rel_xy = (p[:2] - start[:2]).astype(np.float64)
        # 시작점 기준 12시 축과 3시 축 사이의 90도 wedge, 즉 사진 기준 1사분면.
        # 시작점 자체는 grace로 예외 처리하고, 그 밖에서는 오른쪽 위 sector로 못 들어가게 한다.
        return float(np.dot(rel_xy, a12)) >= 0.0 and float(np.dot(rel_xy, a3)) >= 0.0

    def _demo7_task_xy_in_forbidden_start_robot2_gap(self, task_pos: np.ndarray) -> bool:
        if not self.demo7_forbid_start_robot2_gap:
            return False
        p = np.asarray(task_pos, dtype=np.float64).reshape(3)
        start = np.asarray(self._demo7_start_task_pos, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(start[:2])):
            return False

        m_start = max(0.0, self.demo7_forbid_gap_start_margin_m)
        m_r2 = max(0.0, self.demo7_forbid_gap_robot2_margin_m)

        # FK top-view에서 robot2는 시작점의 -x, +y 쪽에 있다.
        # 시작점은 허용하고, 시작점에서 조금 떨어진 뒤부터 robot2까지의 gap만 막는다.
        x_lo = float(ROBOT2_MIN[0]) - m_r2
        x_hi = float(start[0]) - m_start
        y_lo = float(start[1]) + m_start
        y_hi = float(ROBOT2_MAX[1]) + m_r2
        if x_hi <= x_lo or y_hi <= y_lo:
            return False
        return (
            x_lo <= float(p[0]) <= x_hi
            and y_lo <= float(p[1]) <= y_hi
        )

    def _demo7_q_in_forbidden_task_sector(self, q: np.ndarray) -> bool:
        if self.goal_mode != "demo7_place":
            return False
        tcp, tcp_R, _, _, _ = self._fk(np.asarray(q, dtype=np.float32).reshape(6))
        task_pos = self._task_position(tcp, tcp_R)
        return self._demo7_task_xy_in_forbidden_sector(task_pos)

    # ── Observation 생성 ──────────────────────────────────────────────

    def _make_obs(
        self,
        q: np.ndarray,
        tcp: np.ndarray,
        goal: np.ndarray,
        lpts: np.ndarray,
        lradii: np.ndarray,
    ) -> np.ndarray:
        """관측벡터 생성.

        q_norm(6) + e_pos(3) + tcp_pos(3) + topk_d(5) + topk_norm(5) + d_ext(4) + e_ori(10)
        d_ext[:2] 는 테이블+소물(y_4×2, thong) 중 최소 거리(scene_obstacles).
        goal_mode=demo7_place 이면 e_ori는 phase/base/axis/endpoint + 양끝 목표 오차.
        """
        # 1. 관절 각도 정규화
        q_norm = np.clip(q / np.pi, -1.0, 1.0).astype(np.float32)

        # 2. 목표 위치 오차 벡터. PLACE는 TCP가 아니라 그리퍼 끝을 task point로 쓴다.
        task_pos = self._task_position(tcp, self._tcp_R)
        e_pos = np.clip(goal - task_pos, -1.5, 1.5).astype(np.float32)

        # 3. task point 절대 위치 (기존 obs 차원명은 tcp_pos 유지)
        tcp_norm = np.clip(
            task_pos / np.array([0.75, 0.75, 0.85], dtype=np.float32), -1.3, 1.3
        )

        # 4. 자기/부착물 충돌 거리
        geom_pts, geom_radii = self._collision_geometry(tcp, self._tcp_R, lpts, lradii)
        D_surf = link_surface_distance_matrix(geom_pts, geom_radii)
        topk_d, topk_norm = topk_surface_distances(D_surf, k=self.topk)
        topk_d_clip   = np.clip(topk_d / 0.15, -1.5, 2.0).astype(np.float32)
        topk_norm_clip= topk_norm.astype(np.float32)

        # 5. 외부 장애물 거리
        d_t1, d_t2, d_r2, d_fl = compute_ext_obstacle_dists(geom_pts, geom_radii)
        d_ext = np.array([d_t1, d_t2, d_r2, d_fl], dtype=np.float32)
        d_ext_norm = np.clip(d_ext / 0.40, -1.0, 1.0)

        # 6. e_ori(10): 테이블=TCP 방향 오차+padding. demo7_place=phase/base/axis/양끝 오차.
        if self.goal_mode == "demo7_place":
            ms = float(max(self.max_steps, 1))
            frac_ep = float(self._step_count) / ms
            phase_map = {
                "sector_exit": -1.0,
                "base_turn": -0.33,
                "safe_region": 0.33,
                "final": 1.0,
            }
            phase_code = float(phase_map.get(self._demo7_phase, 0.0))
            base_prog = float(
                np.clip(
                    2.0
                    * self._demo7_base_turn_progress(float(q[0]))
                    / max(self.demo7_base_turn_target_rad, 1e-6)
                    - 1.0,
                    -1.0,
                    1.0,
                )
            )
            axis_align = float(np.clip(2.0 * self._carried_axis_x_align(self._tcp_R) - 1.0, -1.0, 1.0))
            endpoint_dist = self._demo7_endpoint_pair_dist(tcp, self._tcp_R)
            endpoint_align = float(np.clip(1.0 - endpoint_dist / 0.20, -1.0, 1.0))
            endpoint_err = np.clip(
                self._demo7_endpoint_error_vector(tcp, self._tcp_R) / 0.25,
                -1.5,
                1.5,
            ).astype(np.float32)
            e_ori_clip = np.concatenate(
                [
                    np.array([phase_code, base_prog, axis_align, endpoint_align], dtype=np.float32),
                    endpoint_err,
                ]
            )
        else:
            e_ori, _ = orientation_error_rotvec(self._tcp_R, self._goal_R)
            e_ori_clip = np.concatenate(
                [np.clip(e_ori / np.pi, -1.0, 1.0).astype(np.float32), np.zeros(7, dtype=np.float32)]
            )

        obs = np.concatenate([
            q_norm,         # 6
            e_pos,          # 3
            tcp_norm,       # 3
            topk_d_clip,    # 5
            topk_norm_clip, # 5
            d_ext_norm,     # 4
            e_ori_clip,     # 10
        ])  # total 36

        if self.obs_noise_std > 0.0:
            obs = obs + self.rng.normal(0.0, self.obs_noise_std, obs.shape).astype(np.float32)

        return obs.astype(np.float32)

    # ── 액션 처리 ─────────────────────────────────────────────────────

    def _process_action(self, a: np.ndarray) -> np.ndarray:
        """액션 → Δq 변환 (adaptive scale 적용)."""
        dq_max = np.array(
            [self.dq_max_pos] * 3 + [self.dq_max_ori] * 3,
            dtype=np.float32,
        )
        if self.adaptive_dq_scale:
            dist = self._tcp_goal_distance_m(self._goal, self._tcp, self._tcp_R)
            scale = np.clip(
                dist / self.adaptive_dq_dist_ref,
                self.adaptive_dq_min_scale,
                self.adaptive_dq_max_scale,
            )
            dq_max = dq_max * scale
        if self.goal_mode == "demo7_place":
            dq_max[5] *= self.demo7_wrist3_dq_scale

        # smooth clamp: 이전 dq [rad] 와의 급변 방지 (단위 통일)
        ddq_limit = np.array(
            [self.ddq_max_pos] * 3 + [self.ddq_max_ori] * 3,
            dtype=np.float32,
        )
        if self.goal_mode == "demo7_place":
            ddq_limit[5] *= self.demo7_wrist3_dq_scale
        raw_dq = a * dq_max
        dq = np.clip(raw_dq, self._dq_prev - ddq_limit, self._dq_prev + ddq_limit)
        return dq.astype(np.float32)

    def _apply_demo7_base_turn_action_bias(self, a: np.ndarray) -> tuple[np.ndarray, float]:
        """PLACE 회전 구간에서는 q0 action이 약해도 base가 목표 방향으로 확실히 돌게 한다."""
        if (
            self.goal_mode != "demo7_place"
            or self.demo7_base_turn_action_bias <= 0.0
            or self._demo7_phase != "base_turn"
        ):
            return a, 0.0

        progress = self._demo7_base_turn_progress(float(self._q[0]))
        if progress >= self.demo7_base_turn_target_rad:
            return a, 0.0
        if self.demo7_base_turn_drive_min_robot2_clearance_m > 0.0:
            tcp, tcp_R, _, lpts, lradii = self._fk(self._q.astype(np.float32))
            geom_pts, geom_radii = self._collision_geometry(tcp, tcp_R, lpts, lradii)
            _, _, d_r2, _ = compute_ext_obstacle_dists(geom_pts, geom_radii)
            if float(d_r2) < self.demo7_base_turn_drive_min_robot2_clearance_m:
                return a, 0.0

        desired = self.demo7_base_turn_direction * self.demo7_base_turn_action_bias
        current_along_desired = self.demo7_base_turn_direction * float(a[0])
        if current_along_desired >= self.demo7_base_turn_action_bias:
            return a, 0.0

        biased = a.copy()
        biased[0] = np.float32(desired)
        return biased, float(desired)

    def _tcp_satisfies_manual_hard_limits(self, tcp: np.ndarray) -> bool:
        """설명서 Area A 밖이고, 어깨 기준 도달 거리 ≤ 730 mm (+소수 여유)."""
        t = tcp.astype(np.float64).reshape(3)
        if tcp_in_manual_singular_zone_xy(
            t, radius_m=self.singular_zone_radius_m, margin_m=0.0
        ):
            return False
        sh = np.array([0.0, 0.0, _IK_BASE_Z], dtype=np.float64)
        if float(np.linalg.norm(t - sh)) > RB3_730ES_MAX_REACH_M + 0.01:
            return False
        return True

    def _q_satisfies_manual_hard_limits(self, q: np.ndarray) -> bool:
        tcp, _, _, _, _ = self._fk(q.astype(np.float32))
        return self._tcp_satisfies_manual_hard_limits(tcp)

    def _clip_q_step_to_manual_workspace(
        self, q_cur: np.ndarray, dq_cmd: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """관절한계 클립 후, 설명서 하드 제한을 만족하도록 Δq 스케일을 줄임.

        Returns
            (q_new, dq_eff)  — dq_eff = q_new - q_cur (실제 적용 관절 변화)
        """
        lo_lim = JOINT_LIMITS[:, 0].astype(np.float32)
        hi_lim = JOINT_LIMITS[:, 1].astype(np.float32)
        q_cur = q_cur.astype(np.float32)
        dq_cmd = dq_cmd.astype(np.float32)

        def q_at(alpha: float) -> np.ndarray:
            return np.clip(
                (q_cur.astype(np.float64) + alpha * dq_cmd.astype(np.float64)).astype(np.float32),
                lo_lim,
                hi_lim,
            ).astype(np.float32)

        q_full = q_at(1.0)
        dq_full = (q_full - q_cur).astype(np.float32)

        if not (self.enforce_rb3_manual_limits and self.manual_limits_hard_clip):
            return q_full, dq_full

        if float(np.max(np.abs(dq_cmd))) < 1e-12:
            qn = np.clip(q_cur, lo_lim, hi_lim).astype(np.float32)
            return qn, np.zeros(6, dtype=np.float32)

        if self._q_satisfies_manual_hard_limits(q_full):
            return q_full, dq_full

        if not self._q_satisfies_manual_hard_limits(q_at(0.0)):
            qn = np.clip(q_cur, lo_lim, hi_lim).astype(np.float32)
            return qn, np.zeros(6, dtype=np.float32)

        lo_a, hi_a = 0.0, 1.0
        for _ in range(22):
            mid = 0.5 * (lo_a + hi_a)
            if self._q_satisfies_manual_hard_limits(q_at(mid)):
                lo_a = mid
            else:
                hi_a = mid
        qn = q_at(lo_a)
        dq_eff = (qn - q_cur).astype(np.float32)
        return qn, dq_eff

    def _demo7_tool_z_angle_deg(
        self, R: np.ndarray, center: np.ndarray | None = None
    ) -> float:
        """TCP z축과 tool-z constraint center 사이 각 [deg]."""
        z = R[:, 2].astype(np.float64).reshape(3)
        zn = float(np.linalg.norm(z))
        z = z / max(zn, 1e-12)
        c = self._demo7_tool_z_center_unit if center is None else center
        c = np.asarray(c, dtype=np.float64).reshape(3)
        c = c / max(float(np.linalg.norm(c)), 1e-12)
        dot = float(np.clip(float(np.dot(z, c)), -1.0, 1.0))
        return float(np.degrees(np.arccos(dot)))

    def _tcp_tool_z_sky_dot(self, R: np.ndarray) -> float:
        """TCP z 단위벡터와 ‘하늘’ 축 ``_demo7_tool_z_sky_up_unit`` 의 내적 (크면 위 향)."""
        z = R[:, 2].astype(np.float64).reshape(3)
        z = z / max(float(np.linalg.norm(z)), 1e-12)
        return float(np.dot(z, self._demo7_tool_z_sky_up_unit))

    def _demo7_tool_z_constraint_params(
        self, q: np.ndarray
    ) -> tuple[np.ndarray, float, float, float]:
        """PLACE final 근처에서 tool-z hard cone을 놓기 자세 쪽으로 점진 완화."""
        center0 = self._demo7_tool_z_center_unit.astype(np.float64).reshape(3)
        center0 = center0 / max(float(np.linalg.norm(center0)), 1e-12)
        cone0 = float(self._demo7_step_tool_z_cone_deg)
        sky0 = float(self._demo7_tool_z_max_sky_dot)
        if (
            self.goal_mode != "demo7_place"
            or self._demo7_phase != "final"
            or self._demo7_tool_z_relax_radius_m <= 1e-6
        ):
            return center0, cone0, sky0, 0.0

        tcp, tcp_R, _, _, _ = self._fk(q.astype(np.float32))
        task = self._task_position(tcp, tcp_R).astype(np.float64)
        dist = float(np.linalg.norm(self._goal_g2.astype(np.float64) - task))
        scale = float(
            np.clip(1.0 - dist / self._demo7_tool_z_relax_radius_m, 0.0, 1.0)
        )
        if scale <= 1e-9:
            return center0, cone0, sky0, 0.0

        if self._demo7_tool_z_relax_center_unit is None:
            center1 = self._goal_R_g2.astype(np.float64)[:, 2].reshape(3)
        else:
            center1 = self._demo7_tool_z_relax_center_unit.astype(np.float64).reshape(3)
        center1 = center1 / max(float(np.linalg.norm(center1)), 1e-12)
        center = (1.0 - scale) * center0 + scale * center1
        center = center / max(float(np.linalg.norm(center)), 1e-12)
        cone1 = cone0 if self._demo7_tool_z_relax_cone_deg is None else float(
            self._demo7_tool_z_relax_cone_deg
        )
        sky1 = sky0 if self._demo7_tool_z_relax_max_sky_dot is None else float(
            self._demo7_tool_z_relax_max_sky_dot
        )
        cone = (1.0 - scale) * cone0 + scale * cone1
        sky = (1.0 - scale) * sky0 + scale * sky1
        return center.astype(np.float64), float(cone), float(sky), scale

    def _clip_q_step_demo7_tool_z_cone(
        self, q_cur: np.ndarray, q_full: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """demo7_place: TCP z 원추 + (옵션) 하늘 방지. 관절 선형 경로에서 스텝 축소.

        설명서 하드 한계와 동시에 만족하는 최대 진행분만 사용.
        """
        if self.goal_mode != "demo7_place":
            return q_full, (q_full - q_cur).astype(np.float32)
        cone_active = self._demo7_step_tool_z_cone_deg > 0.0
        sky_active = self._demo7_forbid_tool_z_sky
        elbow_active = self.demo7_elbow_q3_max_rad is not None
        sector_active = (
            self.demo7_forbid_task_xy_sector
            or (self.demo7_forbid_start_clock_sector and self._demo7_phase == "sector_exit")
            or self.demo7_forbid_start_robot2_gap
        )
        if not cone_active and not sky_active and not elbow_active and not sector_active:
            return q_full, (q_full - q_cur).astype(np.float32)

        q_cur = q_cur.astype(np.float32)
        q_full = q_full.astype(np.float32)
        lo_lim = JOINT_LIMITS[:, 0].astype(np.float32)
        hi_lim = JOINT_LIMITS[:, 1].astype(np.float32)
        center, max_deg, md, _relax_scale = self._demo7_tool_z_constraint_params(q_cur)

        _, R1, _, _, _ = self._fk(q_full)
        q3_limit = (
            None
            if not elbow_active
            else float(self.demo7_elbow_q3_max_rad)
        )
        q3_current_limit = (
            None
            if q3_limit is None
            else max(float(q_cur[2]), q3_limit)
        )

        def _orient_ok(R: np.ndarray) -> bool:
            if cone_active and self._demo7_tool_z_angle_deg(R, center) > max_deg + 1e-3:
                return False
            if sky_active and self._tcp_tool_z_sky_dot(R) > md + 1e-3:
                return False
            return True

        def _elbow_ok(qn: np.ndarray) -> bool:
            if not elbow_active:
                return True
            # 시작 IK가 축 정렬 때문에 q3 제한보다 살짝 밖일 수 있다.
            # 그 경우 base/wrist 등 q3를 악화시키지 않는 이동은 허용하고,
            # q3가 더 커지는 ㄴ자 방향만 막는다.
            return float(qn[2]) <= float(q3_current_limit) + 1e-4

        def _sector_ok(qn: np.ndarray) -> bool:
            return not self._demo7_q_in_forbidden_task_sector(qn)

        def _violation_score(qn: np.ndarray) -> float:
            """이미 제약 밖인 자세에서 빠져나올 수 있도록 위반 정도를 연속값으로 평가."""
            score = 0.0
            _, Rn, _, _, _ = self._fk(qn)
            if cone_active:
                score += max(0.0, self._demo7_tool_z_angle_deg(Rn, center) - max_deg)
            if sky_active:
                score += 120.0 * max(0.0, self._tcp_tool_z_sky_dot(Rn) - md)
            if elbow_active:
                score += 80.0 * max(
                    0.0, float(qn[2]) - float(q3_limit)
                )
            if self.demo7_forbid_task_xy_sector:
                tcp_n, Rn2, _, _, _ = self._fk(qn)
                task_n = self._task_position(tcp_n, Rn2).astype(np.float64)
                sx = max(0.0, float(task_n[0]) - self.demo7_forbid_sector_x_min)
                sy = max(0.0, float(task_n[1]) - self.demo7_forbid_sector_y_min)
                # 금지 섹터는 x/y 둘 다 안쪽일 때만 위반. 한쪽 경계만 벗어나도 0.
                score += 120.0 * min(sx, sy)
            if self.demo7_forbid_start_clock_sector and self._demo7_phase == "sector_exit":
                tcp_n, Rn2, _, _, _ = self._fk(qn)
                task_n = self._task_position(tcp_n, Rn2).astype(np.float64)
                if self._demo7_task_xy_in_forbidden_start_clock_sector(task_n):
                    a12 = np.asarray(self._demo7_start_axis12_unit, dtype=np.float64)
                    a3 = np.asarray(self._demo7_start_axis3_unit, dtype=np.float64)
                    score += 120.0 * max(
                        0.0,
                        min(float(np.dot(task_n[:2], a12)), float(np.dot(task_n[:2], a3))) + 1e-3,
                    )
            if self.demo7_forbid_start_robot2_gap:
                tcp_n, Rn2, _, _, _ = self._fk(qn)
                task_n = self._task_position(tcp_n, Rn2).astype(np.float64)
                start = np.asarray(self._demo7_start_task_pos, dtype=np.float64).reshape(3)
                if np.all(np.isfinite(start[:2])):
                    m_start = max(0.0, self.demo7_forbid_gap_start_margin_m)
                    m_r2 = max(0.0, self.demo7_forbid_gap_robot2_margin_m)
                    x_lo = float(ROBOT2_MIN[0]) - m_r2
                    x_hi = float(start[0]) - m_start
                    y_lo = float(start[1]) + m_start
                    y_hi = float(ROBOT2_MAX[1]) + m_r2
                    if x_lo <= task_n[0] <= x_hi and y_lo <= task_n[1] <= y_hi:
                        dx_exit = min(float(task_n[0]) - x_lo, x_hi - float(task_n[0]))
                        dy_exit = min(float(task_n[1]) - y_lo, y_hi - float(task_n[1]))
                        score += 120.0 * max(0.0, min(dx_exit, dy_exit) + 1e-3)
            return float(score)

        if _orient_ok(R1) and _elbow_ok(q_full) and _sector_ok(q_full):
            return q_full, (q_full - q_cur).astype(np.float32)

        delta = (q_full.astype(np.float64) - q_cur.astype(np.float64)).astype(np.float64)
        if float(np.max(np.abs(delta))) < 1e-12:
            return q_full, (q_full - q_cur).astype(np.float32)

        def q_of(a: float) -> np.ndarray:
            return np.clip(
                (q_cur.astype(np.float64) + a * delta).astype(np.float32),
                lo_lim,
                hi_lim,
            ).astype(np.float32)

        def ok_manual(qn: np.ndarray) -> bool:
            if not (self.enforce_rb3_manual_limits and self.manual_limits_hard_clip):
                return True
            return self._q_satisfies_manual_hard_limits(qn)

        def ok_orient_q(qn: np.ndarray) -> bool:
            _, R, _, _, _ = self._fk(qn)
            return _orient_ok(R)

        def ok_all(a: float) -> bool:
            qn = q_of(a)
            return ok_manual(qn) and ok_orient_q(qn) and _elbow_ok(qn) and _sector_ok(qn)

        if not ok_all(0.0):
            # 이미 제약 밖이면 완전 정지시키면 학습이 deadlock 된다.
            # 현재 action 방향 중 위반 score를 줄이는 최대 진행분만 허용한다.
            base_score = _violation_score(q_cur)
            best_q = q_cur.copy()
            best_score = base_score
            for a_try in (1.0, 0.75, 0.5, 0.25, 0.1, 0.03):
                q_try = q_of(a_try)
                if not ok_manual(q_try):
                    continue
                s_try = _violation_score(q_try)
                if s_try < best_score - 1e-6:
                    best_q = q_try
                    best_score = s_try
            return best_q, (best_q - q_cur).astype(np.float32)
        if ok_all(1.0):
            return q_full, (q_full - q_cur).astype(np.float32)

        # 전체 Δq 조합이 orientation/sector 제약을 깨더라도, 안전한 관절 성분까지
        # 모두 0으로 줄이면 정책이 멈춘 것처럼 보인다. 위치 이동에 중요한 관절 조합부터
        # 부분 적용 후보를 찾아 가능한 만큼 진행시킨다.
        best_q = q_cur.copy()
        best_norm = 0.0
        masks = (
            (0, 1, 2),
            (0, 1),
            (0, 2),
            (1, 2),
            (0,),
            (1,),
            (2,),
            (3, 4),
            (3,),
            (4,),
            (5,),
        )
        for mask in masks:
            masked_delta = np.zeros(6, dtype=np.float64)
            masked_delta[list(mask)] = delta[list(mask)]
            if float(np.max(np.abs(masked_delta))) < 1e-12:
                continue
            for alpha in (1.0, 0.75, 0.5, 0.25, 0.1):
                q_try = np.clip(
                    (q_cur.astype(np.float64) + alpha * masked_delta).astype(np.float32),
                    lo_lim,
                    hi_lim,
                ).astype(np.float32)
                if ok_manual(q_try) and ok_orient_q(q_try) and _elbow_ok(q_try) and _sector_ok(q_try):
                    n_try = float(np.linalg.norm(q_try.astype(np.float64) - q_cur.astype(np.float64)))
                    if n_try > best_norm + 1e-9:
                        best_q = q_try
                        best_norm = n_try
                    break
        if best_norm > 1e-9:
            return best_q, (best_q - q_cur).astype(np.float32)

        lo_a, hi_a = 0.0, 1.0
        for _ in range(26):
            mid = 0.5 * (lo_a + hi_a)
            if ok_all(mid):
                lo_a = mid
            else:
                hi_a = mid
        qn = q_of(lo_a)
        return qn, (qn - q_cur).astype(np.float32)

    def _demo7_floor_clearance_for_q(self, q: np.ndarray) -> float:
        """PLACE payload geometry(그리퍼+웨더스트립)의 테이블 상면 기준 표면 거리 [m]."""
        tcp, tcp_R, _, lpts, lradii = self._fk(np.asarray(q, dtype=np.float32).reshape(6))
        payload_pts, payload_radii = self._carried_collision_points(tcp, tcp_R)
        if len(payload_pts) == 0:
            payload_pts = np.asarray([self._task_position(tcp, tcp_R)], dtype=np.float32)
            payload_radii = np.zeros(1, dtype=np.float32)
        z_min = float(
            np.min(payload_pts[:, 2].astype(np.float64) - payload_radii.astype(np.float64))
        )
        return z_min - float(self.tcp_min_z)

    def _clip_q_step_demo7_floor(
        self, q_cur: np.ndarray, q_full: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """PLACE에서 그리퍼/웨더스트립이 테이블 상면 아래로 들어가는 step을 막는다."""
        if self.goal_mode != "demo7_place":
            return q_full, (q_full - q_cur).astype(np.float32)

        q_cur = q_cur.astype(np.float32)
        q_full = q_full.astype(np.float32)
        d_full = self._demo7_floor_clearance_for_q(q_full)
        if d_full >= 0.0:
            return q_full, (q_full - q_cur).astype(np.float32)

        delta = (q_full.astype(np.float64) - q_cur.astype(np.float64)).astype(np.float64)
        if float(np.max(np.abs(delta))) < 1e-12:
            return q_cur, np.zeros(6, dtype=np.float32)

        lo_lim = JOINT_LIMITS[:, 0].astype(np.float32)
        hi_lim = JOINT_LIMITS[:, 1].astype(np.float32)

        def q_of(alpha: float) -> np.ndarray:
            return np.clip(
                (q_cur.astype(np.float64) + alpha * delta).astype(np.float32),
                lo_lim,
                hi_lim,
            ).astype(np.float32)

        d_cur = self._demo7_floor_clearance_for_q(q_cur)
        if d_cur < 0.0:
            # 이미 땅속이면 더 깊게 들어가는 action은 막고, 가장 덜 나쁜 진행분만 허용한다.
            best_q = q_cur.copy()
            best_d = d_cur
            for alpha in (1.0, 0.75, 0.5, 0.25, 0.1, 0.03):
                q_try = q_of(alpha)
                d_try = self._demo7_floor_clearance_for_q(q_try)
                if d_try > best_d + 1e-6:
                    best_q = q_try
                    best_d = d_try
            return best_q, (best_q - q_cur).astype(np.float32)

        lo_a, hi_a = 0.0, 1.0
        for _ in range(24):
            mid = 0.5 * (lo_a + hi_a)
            if self._demo7_floor_clearance_for_q(q_of(mid)) >= 0.0:
                lo_a = mid
            else:
                hi_a = mid
        qn = q_of(lo_a)
        return qn, (qn - q_cur).astype(np.float32)

    def _demo7_external_clearance_for_q(self, q: np.ndarray) -> float:
        """PLACE collision geometry의 테이블/Y지그/thong/robot2 최소 표면 거리 [m]."""
        tcp, tcp_R, _, lpts, lradii = self._fk(np.asarray(q, dtype=np.float32).reshape(6))
        geom_pts, geom_radii = self._collision_geometry(tcp, tcp_R, lpts, lradii)
        d_t1, d_t2, d_r2, _ = compute_ext_obstacle_dists(geom_pts, geom_radii)
        return float(min(d_t1, d_t2, d_r2))

    def _clip_q_step_demo7_external_collisions(
        self, q_cur: np.ndarray, q_full: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """PLACE에서 실제 외부 장애물 관통 step을 hard-clip한다.

        접근 reward가 아무리 커도 robot2/테이블/Y지그/thong 안으로 들어가는 action은
        실행하지 않게 해서 reward-vs-penalty 크기 싸움을 없앤다.
        """
        if self.goal_mode != "demo7_place":
            return q_full, (q_full - q_cur).astype(np.float32)

        q_cur = q_cur.astype(np.float32)
        q_full = q_full.astype(np.float32)
        hard_tol = float(self.ext_coll_tol)
        if self._demo7_external_clearance_for_q(q_full) >= hard_tol:
            return q_full, (q_full - q_cur).astype(np.float32)

        delta = (q_full.astype(np.float64) - q_cur.astype(np.float64)).astype(np.float64)
        if float(np.max(np.abs(delta))) < 1e-12:
            return q_cur, np.zeros(6, dtype=np.float32)

        lo_lim = JOINT_LIMITS[:, 0].astype(np.float32)
        hi_lim = JOINT_LIMITS[:, 1].astype(np.float32)

        def q_of(alpha: float) -> np.ndarray:
            return np.clip(
                (q_cur.astype(np.float64) + alpha * delta).astype(np.float32),
                lo_lim,
                hi_lim,
            ).astype(np.float32)

        d_cur = self._demo7_external_clearance_for_q(q_cur)
        if d_cur < hard_tol:
            # 이미 관통 중이면 더 깊게 들어가는 action은 막고, 빠져나오는 방향만 허용한다.
            best_q = q_cur.copy()
            best_d = d_cur
            for alpha in (1.0, 0.75, 0.5, 0.25, 0.1, 0.03):
                q_try = q_of(alpha)
                d_try = self._demo7_external_clearance_for_q(q_try)
                if d_try > best_d + 1e-6:
                    best_q = q_try
                    best_d = d_try
            return best_q, (best_q - q_cur).astype(np.float32)

        lo_a, hi_a = 0.0, 1.0
        for _ in range(24):
            mid = 0.5 * (lo_a + hi_a)
            if self._demo7_external_clearance_for_q(q_of(mid)) >= hard_tol:
                lo_a = mid
            else:
                hi_a = mid
        qn = q_of(lo_a)
        return qn, (qn - q_cur).astype(np.float32)

    # ── 자기 충돌 보상 ────────────────────────────────────────────────

    def _self_coll_reward(
        self,
        lpts: np.ndarray,
        lradii: np.ndarray,
    ) -> tuple[float, bool]:
        """자기 충돌 소프트/하드 보상 + 충돌 여부."""
        D_surf = link_surface_distance_matrix(lpts, lradii)
        valid  = D_surf[~np.isnan(D_surf)]
        if len(valid) == 0:
            return 0.0, False

        d_min = float(np.nanmin(D_surf))
        if d_min < self.self_coll_tol:
            return -self.self_collision_penalty, True

        if d_min < self.self_safe_margin:
            r = -self.self_safety_weight * (self.self_safe_margin - d_min)
        else:
            r = 0.0
        return r, False

    # ── ROS2 / FK 공통 스텝 ───────────────────────────────────────────

    def _get_q(self) -> np.ndarray:
        if self.ros is not None:
            return self.ros.get_joint_pos()
        return self._q.copy()

    def _send_q(self, q_target: np.ndarray, duration: float) -> None:
        if self.ros is not None:
            self.ros.send_joint_positions(q_target, duration_sec=duration)
            time.sleep(self.step_sleep)
        else:
            self._q = q_target.copy()

    def _demo7_squeeze_q_sky_keep_tcp(self, q0: np.ndarray) -> np.ndarray:
        """FK TCP **위치**는 유지하고 툴 z 가 ``dot(z,up)<=max_sky_dot`` 를 만족하도록 q만 조정.

        목표 회전 행렬만 클램프해서는 ``fk_full(q)`` 의 실제 플랜지 자세가 안 바뀌므로,
        에피소드 시작 ``q``(G1 IK 결과)에 반드시 적용한다.
        """
        if not self._demo7_forbid_tool_z_sky:
            return np.asarray(q0, dtype=np.float32).reshape(6).copy()
        q0 = np.asarray(q0, dtype=np.float32).reshape(6)
        tcp0, R0, _, _, _ = self._fk(q0)
        if self._tcp_tool_z_sky_dot(R0) <= self._demo7_tool_z_max_sky_dot + 1e-4:
            return q0.copy()
        p_hold = self._task_position(tcp0, R0).astype(np.float64).reshape(3)
        lo = JOINT_LIMITS[:, 0].astype(np.float64)
        hi = JOINT_LIMITS[:, 1].astype(np.float64)
        x0 = np.clip(q0.astype(np.float64), lo, hi)
        up = self._demo7_tool_z_sky_up_unit
        md = float(self._demo7_tool_z_max_sky_dot)
        wpos = 150.0
        wsky = 800.0

        def _sky_pen(zv: np.ndarray) -> float:
            zn = float(np.linalg.norm(zv))
            z = zv.astype(np.float64) / max(zn, 1e-12)
            sxy = float(np.dot(z, up))
            d = max(0.0, sxy - md)
            return d * d

        def _obj(qv: np.ndarray) -> float:
            T = fk_full(np.asarray(qv, dtype=np.float64))[0]
            ep = self._task_position_from_T(T).astype(np.float64) - p_hold
            z = T[:3, 2].astype(np.float64)
            return wpos * float(np.dot(ep, ep)) + wsky * _sky_pen(z)

        try:
            from scipy.optimize import minimize as _sp_minimize
        except ImportError:
            logging.getLogger(__name__).warning(
                "demo7: scipy 없음 — TCP 하늘 방지 q-스퀴즈 생략"
            )
            return q0.copy()
        res = _sp_minimize(
            _obj,
            x0,
            method="L-BFGS-B",
            bounds=[(float(lo[i]), float(hi[i])) for i in range(6)],
            options={"maxiter": 220, "ftol": 1e-11},
        )
        q1 = np.asarray(res.x, dtype=np.float32).reshape(6)
        _, R1, _, _, _ = self._fk(q1)
        s0 = self._tcp_tool_z_sky_dot(R0)
        s1 = self._tcp_tool_z_sky_dot(R1)
        if s1 <= md + 1e-3:
            return q1
        if s1 < s0 - 1e-4:
            return q1
        return q0.copy()

    def _is_demo7_place_start_safe(self, q: np.ndarray) -> bool:
        """demo7_place G1 시작: 외부 AABB·바닥·로봇2 + 자기 충돌 + 작업공간 + (옵션) 특이구역."""
        tcp, tcp_R, _, lpts, lradii = self._fk(q)
        geom_pts, geom_radii = self._collision_geometry(tcp, tcp_R, lpts, lradii)
        D_surf = link_surface_distance_matrix(geom_pts, geom_radii)
        d_self = float(np.nanmin(D_surf))
        if d_self < max(self.q0_safe_threshold, self.q0_self_min_clearance):
            return False
        d_t1, d_t2, d_r2, d_fl = compute_ext_obstacle_dists(geom_pts, geom_radii)
        if min(d_t1, d_t2, d_r2, d_fl) <= self.q0_ext_clearance:
            return False
        _, ws_viol = workspace_reward(
            geom_pts.astype(np.float32),
            collision_penalty=0.0,
            safety_weight=0.0,
            collision_tol=0.0,
        )
        if ws_viol:
            return False
        if self.enforce_rb3_manual_limits and tcp_in_manual_singular_zone_xy(
            tcp.astype(np.float64),
            radius_m=self.singular_zone_radius_m,
            margin_m=self.singular_goal_margin_m,
        ):
            return False
        return True

    def _demo7_refine_q_avoid_obstacles(
        self,
        q_seed: np.ndarray,
        p_tgt: np.ndarray,
        R_tgt: np.ndarray,
        *,
        maxiter: int = 160,
    ) -> np.ndarray | None:
        """G1 근처 TCP·툴 방향을 유지하면서 외부/자기/작업공간 침투를 줄이도록 q 정제."""
        try:
            from scipy.optimize import minimize as _sp_minimize
        except ImportError:
            return None
        p_tgt = np.asarray(p_tgt, dtype=np.float64).reshape(3)
        R_tgt = np.asarray(R_tgt, dtype=np.float64).reshape(3, 3)
        zt = R_tgt[:, 2].astype(np.float64)
        zt = zt / max(float(np.linalg.norm(zt)), 1e-12)
        lo = JOINT_LIMITS[:, 0].astype(np.float64)
        hi = JOINT_LIMITS[:, 1].astype(np.float64)
        bounds = [(float(lo[i]), float(hi[i])) for i in range(6)]
        x0 = np.clip(np.asarray(q_seed, dtype=np.float64).reshape(6), lo, hi)
        sup = None
        md = 0.0
        w_sky = 0.0
        if self._demo7_forbid_tool_z_sky:
            sup = self._demo7_tool_z_sky_up_unit.astype(np.float64).reshape(3)
            sup = sup / max(float(np.linalg.norm(sup)), 1e-12)
            md = float(self._demo7_tool_z_max_sky_dot)
            w_sky = 650.0
        clear = float(self.q0_ext_clearance)
        th_self = max(float(self.q0_safe_threshold), float(self.q0_self_min_clearance))
        w_pos = 220.0
        w_ori = 2.4
        w_ext = 140.0
        w_self = 110.0
        w_ws = 75.0
        m_ws = float(WORKSPACE_MARGIN)

        def _obj(qv: np.ndarray) -> float:
            T07, joints, _, _ = fk_full(np.asarray(qv, dtype=np.float64))
            p = T07[:3, 3].astype(np.float64)
            ep = p - p_tgt
            z = T07[:3, 2].astype(np.float64)
            zn = float(np.linalg.norm(z))
            z = z / max(zn, 1e-12)
            ang = float(np.arccos(np.clip(float(np.dot(z, zt)), -1.0, 1.0)))
            lpts, lradii = link_collision_points(joints)
            geom_pts, geom_radii = self._collision_geometry(p, T07[:3, :3], lpts, lradii)
            d_t1, d_t2, d_r2, d_fl = compute_ext_obstacle_dists(geom_pts, geom_radii)
            D_surf = link_surface_distance_matrix(geom_pts, geom_radii)
            d_self = float(np.nanmin(D_surf))
            d_ws = workspace_min_clearance_m(geom_pts)
            pen_ext = sum(max(0.0, clear - float(d)) ** 2 for d in (d_t1, d_t2, d_r2, d_fl))
            pen_self = max(0.0, th_self - d_self) ** 2
            pen_ws = max(0.0, m_ws - d_ws) ** 2
            if d_ws < 0.0:
                pen_ws += (-d_ws) ** 2 * 320.0
            c = (
                w_pos * float(np.dot(ep, ep))
                + w_ori * (ang * ang)
                + w_ext * pen_ext
                + w_self * pen_self
                + w_ws * pen_ws
            )
            if sup is not None:
                sxy = float(np.dot(z, sup))
                if sxy > md:
                    c += w_sky * (sxy - md) ** 2
            return c

        res = _sp_minimize(
            _obj,
            x0,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": int(maxiter), "ftol": 1e-10},
        )
        q_out = np.asarray(res.x, dtype=np.float32).reshape(6)
        T1 = fk_full(q_out.astype(np.float64))[0]
        p1 = T1[:3, 3].astype(np.float64)
        err1 = float(np.linalg.norm(p1 - p_tgt))
        lim = _DEMO7_G1_IK_ACCEPT_TCP_POS_M + _DEMO7_START_TCP_SLACK_M
        if err1 > lim:
            return None
        return q_out

    def _demo7_random_nudge_until_safe(
        self,
        q0: np.ndarray,
        p_g1: np.ndarray,
    ) -> np.ndarray:
        """정제 실패 시 관절 공간에서 소량 탐색해 무충돌·G1 근처 유지."""
        q0 = np.asarray(q0, dtype=np.float32).reshape(6)
        p_g1 = np.asarray(p_g1, dtype=np.float64).reshape(3)
        lo = JOINT_LIMITS[:, 0].astype(np.float64)
        hi = JOINT_LIMITS[:, 1].astype(np.float64)
        lim = _DEMO7_G1_IK_ACCEPT_TCP_POS_M + _DEMO7_START_TCP_SLACK_M
        if self._is_demo7_place_start_safe(q0):
            return q0.copy()
        for _ in range(80):
            delta = self.rng.normal(0.0, 0.065, size=6).astype(np.float64)
            q_try = np.clip(q0.astype(np.float64) + delta, lo, hi).astype(np.float32)
            if not self._is_demo7_place_start_safe(q_try):
                continue
            tcp_t, tcp_R_t, _, _, _ = self._fk(q_try)
            task_t = self._task_position(tcp_t, tcp_R_t)
            if float(np.linalg.norm(task_t.astype(np.float64) - p_g1)) <= lim:
                return q_try
        return q0.copy()

    def _demo7_place_start_q(self) -> np.ndarray:
        """PLACE 에피소드 시작 관절: 명시 q0 > G1 IK(다중 시드).

        ``demo7_place_start_at_g1`` 이 True이면 **절대 HOME_Q로 폴백하지 않음**
        (폴백 시 ``episode_reset(joint_target=HOME)`` 가 나가 실제로 홈→G1 두 동작이 보임).
        """
        if self.demo7_place_q0 is not None:
            # 실기/명시 시작 자세: 스퀴즈·정제로 망가뜨리지 않고 관절 한계만 클립
            lo = JOINT_LIMITS[:, 0].astype(np.float32)
            hi = JOINT_LIMITS[:, 1].astype(np.float32)
            return np.clip(self.demo7_place_q0.copy(), lo, hi)
        if not self.demo7_place_start_at_g1:
            return HOME_Q.copy()

        tgt_task = self._goal_g1.astype(np.float64).reshape(3)
        tgt_tcp = self._demo7_tcp_target_for_task_goal(
            tgt_task, self._goal_R_g1.astype(np.float64)
        ).astype(np.float64)
        lo = JOINT_LIMITS[:, 0].astype(np.float64)
        hi = JOINT_LIMITS[:, 1].astype(np.float64)
        h64 = HOME_Q.astype(np.float64).reshape(6)

        seeds: list[np.ndarray] = []
        for i in range(len(_DEMO7_G1_IK_SEED_DELTAS)):
            seeds.append(np.clip(h64 + _DEMO7_G1_IK_SEED_DELTAS[i], lo, hi))
        if self._ep_count > 1:
            qp = np.asarray(self._q, dtype=np.float64).reshape(6)
            if float(np.max(np.abs(qp))) > 1e-5:
                seeds.append(np.clip(qp, lo, hi))

        best_q = HOME_Q.astype(np.float32).copy()
        best_err = float("inf")
        best_safe_q: np.ndarray | None = None
        best_safe_err = float("inf")
        log = logging.getLogger(__name__)
        for seed in seeds:
            q_ik = solve_tcp_position_ik_dls(
                tgt_tcp.astype(np.float32),
                seed.astype(np.float32),
                max_iters=_DEMO7_G1_IK_MAX_ITERS,
                pos_tol=2e-3,
            )
            tcp_ik, tcp_R_ik, _, _, _ = self._fk(q_ik)
            task_ik = self._task_position(tcp_ik, tcp_R_ik)
            err = float(np.linalg.norm(task_ik.astype(np.float64) - tgt_task))
            if err < best_err:
                best_err = err
                best_q = q_ik
            if err <= _DEMO7_G1_IK_ACCEPT_TCP_POS_M and self._is_demo7_place_start_safe(q_ik):
                if err < best_safe_err:
                    best_safe_err = err
                    best_safe_q = q_ik
        if best_safe_q is not None and best_safe_err <= _DEMO7_G1_IK_ACCEPT_TCP_POS_M:
            best_q = best_safe_q.astype(np.float32)
            best_err = best_safe_err

        if best_err > _DEMO7_G1_IK_ACCEPT_TCP_POS_M:
            log.warning(
                "demo7_place: G1 IK best TCP error %.1f mm (tight limit %.0f mm) — "
                "still using best q (no HOME joint_target; avoids visible home-then-G1)",
                best_err * 1000.0,
                _DEMO7_G1_IK_ACCEPT_TCP_POS_M * 1000.0,
            )
        elif best_err > 0.025:
            log.info(
                "demo7_place: G1 IK using best TCP error %.1f mm (>25 mm tight tol)",
                best_err * 1000.0,
            )
        # 위치가 G1 근처면 TCP z를 목표1 회전(_goal_R_g1)에 맞춰 테이블 쪽 자세로 정제
        if best_err <= _DEMO7_G1_IK_ACCEPT_TCP_POS_M:
            q_ref = _refine_q_for_demo7_g1_pose(
                best_q,
                tgt_tcp,
                self._goal_R_g1.astype(np.float64),
                sky_up_unit=(
                    self._demo7_tool_z_sky_up_unit
                    if self._demo7_forbid_tool_z_sky
                    else None
                ),
                max_sky_dot=self._demo7_tool_z_max_sky_dot,
            )
            if q_ref is not None:
                tcp_r, tcp_R_r, _, _, _ = self._fk(q_ref)
                task_r = self._task_position(tcp_r, tcp_R_r)
                err_r = float(np.linalg.norm(task_r.astype(np.float64) - tgt_task))
                if err_r <= _DEMO7_G1_IK_ACCEPT_TCP_POS_M:
                    best_q = q_ref
        if self._demo7_forbid_tool_z_sky:
            best_q = self._demo7_squeeze_q_sky_keep_tcp(best_q)
        qr = self._demo7_refine_q_avoid_obstacles(
            best_q,
            tgt_tcp,
            self._goal_R_g1.astype(np.float64),
        )
        if qr is not None:
            best_q = qr
        if not self._is_demo7_place_start_safe(best_q):
            best_q = self._demo7_random_nudge_until_safe(best_q, tgt_task)
        if not self._is_demo7_place_start_safe(best_q):
            log.warning(
                "demo7_place: G1 시작 자세가 외부·자기·작업공간 무충돌 조건을 만족하지 못함 "
                "(q0_ext_clearance·scene AABB·FK 동기 확인)"
            )
        return best_q

    def _reset_demo7_place_episode(self) -> None:
        """에피소드 시작 TCP를 빨간 구(G1)에 맞춤; 보상·e_pos 목표는 목표2만."""
        q0_tgt = self._demo7_place_start_q()
        q0_tgt = np.asarray(q0_tgt, dtype=np.float32).reshape(6)
        if self.ros is not None:
            # 홈을 거치지 않고 빨간 구(G1) 자세로 바로 리셋 — episode_reset(joint_target=...)
            ok = self.ros.episode_reset(
                home_duration=self.q0_move_duration,
                home_tolerance=0.08,
                joint_target=q0_tgt,
            )
            if not ok:
                self.ros.get_logger().warn(
                    "demo7_place: episode_reset(G1 joint_target) wait timed out; retry once"
                )
                self.ros.episode_reset(
                    home_duration=max(2.5, float(self.q0_move_duration) * 2.0),
                    home_tolerance=0.12,
                    joint_target=q0_tgt,
                )
            self._q = self.ros.get_joint_pos()
        else:
            self._q = q0_tgt.copy()
        if self.demo7_use_safe_region:
            self._demo7_phase = (
                "sector_exit" if self.demo7_forbid_start_clock_sector else "base_turn"
            )
            # 관측은 최종 목표 G2를 계속 보여주되, 초반에는 금지 sector에서 왼쪽으로
            # 빠져나간 뒤 base가 TABLE1 쪽으로 도는 것을 우선한다.
            self._goal[:] = self._goal_g2
        else:
            self._demo7_phase = "final"
            self._goal[:] = self._goal_g2

    # ── reset ─────────────────────────────────────────────────────────

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[np.ndarray, dict]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        # 에피소드 SR 업데이트 (첫 에피소드는 skip)
        if self._ep_count > 0 and hasattr(self, "_last_success"):
            self._sr_buf.append(int(self._last_success))

        self._ep_count  += 1
        self._step_count = 0
        self._dq_prev    = np.zeros(6, dtype=np.float32)

        # ── 초기 관절 자세 + 목표 ─────────────────────────────────
        if self.goal_mode == "demo7_place":
            self._reset_demo7_place_episode()
        else:
            # RT1 (고정 시작): HOME으로 복귀 후 시작
            # RT2/RT3 (랜덤 시작): 직접 랜덤 q0로 이동.
            #   단, 이전 에피소드가 robot2 충돌로 끝난 경우 로봇이 robot2 안에 박혀있을 수 있으므로
            #   현재 FK 위치가 robot2에 0.05m 이내이면 HOME으로 먼저 빠져나온 뒤 q0로 이동.
            if self.ros is not None and not self.randomize_start:
                self.ros.episode_reset(home_duration=self.q0_move_duration)
            elif self.ros is not None and self.randomize_start:
                # 이전 에피소드 종료 시 physics가 pause된 상태 → 현재 관절각 읽기
                q_curr = self.ros.get_joint_pos()
                _, _, _, lpts_curr, lradii_curr = self._fk(q_curr)
                _, _, d_r2_curr, _ = compute_ext_obstacle_dists(lpts_curr, lradii_curr)
                if d_r2_curr < 0.05:
                    # robot2 너무 가까움: unpause → HOME 복귀 → pause 다시
                    self.ros.episode_reset(home_duration=self.q0_move_duration)
                    self.ros.pause_physics()

            if self.randomize_start and self.q0_max_start_goal_dist is not None:
                # FK 상에서만 (q0, goal) 페어를 여러 번 뽑고, 통과한 q0를 Gazebo에는 1회만 전송
                ok_pair = False
                q_pick = HOME_Q.copy()
                for _ in range(self.q0_pair_sample_tries):
                    q0 = self._sample_safe_start()
                    g = self._sample_goal()
                    tcp_try, tcp_R_try, _, _, _ = self._fk(q0)
                    if (
                        self._tcp_goal_distance_m(g, tcp_try, tcp_R_try)
                        > self.q0_max_start_goal_dist
                    ):
                        continue
                    if not _reachable(g, tol=0.08):
                        continue
                    self._goal = g
                    q_pick = q0
                    ok_pair = True
                    break
                if not ok_pair:
                    self._goal = self._sample_goal()
                    q_pick = HOME_Q.copy()
                if self.ros is not None:
                    # 이전 에피소드 종료 시 pause된 상태 → q0 명령 전송 → unpause → 대기
                    self.ros.send_joint_positions(q_pick, duration_sec=self.q0_move_duration)
                    self.ros.unpause_physics()
                    self.ros.wait_for_joint_target(
                        q_pick,
                        tolerance_rad=0.08,
                        timeout_sec=self.q0_move_duration + 3.0,
                    )
                    self._q = self.ros.get_joint_pos()
                else:
                    self._q = q_pick.copy()
            elif self.randomize_start:
                q0 = self._sample_safe_start()
                if self.ros is not None:
                    # 이전 에피소드 종료 시 pause된 상태 → q0 명령 전송 → unpause → 대기
                    self.ros.send_joint_positions(q0, duration_sec=self.q0_move_duration)
                    self.ros.unpause_physics()
                    self.ros.wait_for_joint_target(
                        q0,
                        tolerance_rad=0.08,
                        timeout_sec=self.q0_move_duration + 3.0,
                    )
                    self._q = self.ros.get_joint_pos()
                else:
                    self._q = q0.copy()
                self._goal = self._sample_goal()
            else:
                # RT1 고정 시작: episode_reset()에서 이미 HOME으로 이동됨
                if self.ros is not None:
                    self._q = self.ros.get_joint_pos()
                else:
                    self._q = HOME_Q.copy()
                self._goal = self._sample_goal()

        # 랜덤 시작 위치가 충돌이면 에피소드 무효화 → 홈 복귀, 카운트 취소
        if self.skip_start_collision and self.randomize_start and self.goal_mode != "demo7_place":
            tcp_i, tcp_R_i, _, lpts_i, lradii_i = self._fk(self._q)
            geom_i, geom_ri = self._collision_geometry(tcp_i, tcp_R_i, lpts_i, lradii_i)
            d_t1_i, d_t2_i, d_r2_i, d_fl_i = compute_ext_obstacle_dists(geom_i, geom_ri)
            if min(d_t1_i, d_t2_i, d_r2_i, d_fl_i) < self.ext_coll_tol:
                self._ep_count = max(0, self._ep_count - 1)
                self._q = HOME_Q.copy()
                if self.ros is not None:
                    self.ros.episode_reset(home_duration=self.q0_move_duration)
                    self._q = self.ros.get_joint_pos()
                self._goal = self._sample_goal()

        if self.ros is not None:
            # FK 좌표 → Gazebo 월드 좌표 변환 후 마커 표시
            # (성공 판정·보상은 전부 FK 기준; 마커만 실패하면 화면과 수치가 어긋남)
            try:
                if self.goal_mode == "demo7_place":
                    # 빨강=목표1(웨이포인트), 녹색=목표2(플레이스 도착·RL 위치 목표)
                    gw1 = self._goal_g1.astype(np.float64) + ROBOT1_WORLD
                    gw2 = self._goal_g2.astype(np.float64) + ROBOT1_WORLD
                    if not self.ros._marker_spawned:
                        ok_r = self.ros.spawn_goal_marker(
                            float(gw1[0]), float(gw1[1]), float(gw1[2])
                        )
                    else:
                        ok_r = self.ros.move_goal_marker(
                            float(gw1[0]), float(gw1[1]), float(gw1[2])
                        )
                    if not self.ros._place_goal2_marker_spawned:
                        ok_g2 = self.ros.spawn_place_goal2_marker(
                            float(gw2[0]), float(gw2[1]), float(gw2[2])
                        )
                    else:
                        ok_g2 = self.ros.move_place_goal2_marker(
                            float(gw2[0]), float(gw2[1]), float(gw2[2])
                        )
                    if not ok_r:
                        self.ros.get_logger().warn(
                            f"goal_marker(G1) 배치 실패 FK={self._goal_g1} world={gw1}"
                        )
                    if not ok_g2:
                        self.ros.get_logger().warn(
                            f"place_goal2_marker 배치 실패 FK={self._goal_g2} world={gw2}"
                        )
                    tcp_g2 = self._demo7_tcp_target_for_task_goal(
                        self._goal_g2.astype(np.float64),
                        self._goal_R_g2.astype(np.float64),
                    )
                    _, endpoint_targets = self._carried_endpoint_points(
                        tcp_g2, self._goal_R_g2.astype(np.float64)
                    )
                    for endpoint_i in (0, 1):
                        epw = endpoint_targets[endpoint_i].astype(np.float64) + ROBOT1_WORLD
                        if not self.ros._place_endpoint_marker_spawned[endpoint_i]:
                            ok_ep = self.ros.spawn_place_endpoint_marker(
                                endpoint_i, float(epw[0]), float(epw[1]), float(epw[2])
                            )
                        else:
                            ok_ep = self.ros.move_place_endpoint_marker(
                                endpoint_i, float(epw[0]), float(epw[1]), float(epw[2])
                            )
                        if not ok_ep:
                            self.ros.get_logger().warn(
                                f"place_endpoint_marker_{endpoint_i} 배치 실패 FK={endpoint_targets[endpoint_i]} world={epw}"
                            )
                else:
                    if self.ros._place_goal2_marker_spawned:
                        try:
                            self.ros._delete_place_goal2_marker()
                        except Exception:
                            pass
                    gw = self._goal.astype(np.float64) + ROBOT1_WORLD
                    if not self.ros._marker_spawned:
                        ok_m = self.ros.spawn_goal_marker(
                            float(gw[0]), float(gw[1]), float(gw[2])
                        )
                    else:
                        ok_m = self.ros.move_goal_marker(
                            float(gw[0]), float(gw[1]), float(gw[2])
                        )
                    if not ok_m:
                        self.ros.get_logger().warn(
                            f"goal_marker 배치 실패 (FK goal={self._goal}, world={gw}) — "
                            "Gazebo 구 위치가 학습 목표와 다를 수 있음"
                        )
            except Exception as e:
                self.ros.get_logger().warn(
                    f"goal_marker 예외: {e} (goal_mode={self.goal_mode}, FK goal={self._goal})"
                )
            try:
                self.ros.unpause_physics()
            except Exception:
                pass

        # FK 계산
        tcp, tcp_R, _, lpts, lradii = self._fk(self._q)
        self._tcp       = tcp
        self._tcp_R     = tcp_R
        if self.goal_mode == "demo7_place":
            self._demo7_start_task_pos = self._task_position(tcp, tcp_R).astype(np.float64)
            axis12 = self._demo7_start_task_pos[:2].astype(np.float64)
            n12 = float(np.linalg.norm(axis12))
            if n12 > 1e-9:
                axis12 = axis12 / n12
                axis3 = np.array([axis12[1], -axis12[0]], dtype=np.float64)
                self._demo7_start_axis12_unit = axis12
                self._demo7_start_axis3_unit = axis3 / max(float(np.linalg.norm(axis3)), 1e-12)
            else:
                self._demo7_start_axis12_unit = np.full(2, np.nan, dtype=np.float64)
                self._demo7_start_axis3_unit = np.full(2, np.nan, dtype=np.float64)
        if self.goal_mode == "demo7_place":
            self._goal_R = self._goal_R_g2.copy()
        else:
            self._goal_R = self._sample_goal_R()  # 방향 목표 리셋 (모드별 샘플링)
        # moving 모드 동역학 상태 초기화
        self._w_goal_R[:]     = 0.0
        self._w_goal_R_des    = self._sample_w_goal_des() if self.goal_ori_mode == "moving" else np.zeros(3)
        self._t_ori_resample  = 0.0
        self._prev_dist = self._tcp_goal_distance_m(self._goal, self._tcp, self._tcp_R)
        if self.goal_mode == "demo7_place" and self._demo7_phase == "safe_region":
            geom0, geom_r0 = self._collision_geometry(self._tcp, self._tcp_R, lpts, lradii)
            _, _, d_r2_0, _ = compute_ext_obstacle_dists(geom0, geom_r0)
            task0 = self._task_position(self._tcp, self._tcp_R)
            self._demo7_prev_safe_score = self._demo7_safe_region_score(task0, d_r2_0)
        else:
            self._demo7_prev_safe_score = 0.0
        if self.goal_mode == "demo7_place":
            task0 = self._task_position(self._tcp, self._tcp_R)
            self._demo7_prev_base_heading_err = self._demo7_base_heading_error(
                task0, self._goal_g2
            )
            self._demo7_start_base_q = float(self._q[0])
            self._demo7_prev_base_turn_progress = self._demo7_base_turn_progress(
                float(self._q[0])
            )
            self._demo7_prev_sector_exit_score = self._demo7_sector_exit_score(task0)
            self._demo7_start_wrist3_q = float(self._q[5])
            self._demo7_prev_final_x_abs = float(abs(float(self._goal_g2[0]) - float(task0[0])))
            self._demo7_prev_final_y_abs = float(abs(float(self._goal_g2[1]) - float(task0[1])))
            self._demo7_prev_final_xy_dist = float(
                np.linalg.norm(
                    self._goal_g2[:2].astype(np.float64) - task0[:2].astype(np.float64)
                )
            )
            self._demo7_prev_final_z_abs = float(abs(float(self._goal_g2[2]) - float(task0[2])))
            self._demo7_prev_final_near_score = self._demo7_final_near_score(
                self._tcp_goal_distance_m(self._goal_g2, self._tcp, self._tcp_R)
            )
            self._demo7_prev_endpoint_dist = self._demo7_endpoint_pair_dist(self._tcp, self._tcp_R)
        else:
            self._demo7_prev_base_heading_err = 0.0
            self._demo7_prev_base_turn_progress = 0.0
            self._demo7_prev_sector_exit_score = 0.0
            self._demo7_start_wrist3_q = 0.0
            self._demo7_prev_final_x_abs = 0.0
            self._demo7_prev_final_y_abs = 0.0
            self._demo7_prev_final_xy_dist = 0.0
            self._demo7_prev_final_z_abs = 0.0
            self._demo7_prev_final_near_score = 0.0
            self._demo7_prev_endpoint_dist = 0.0
        # 방향 오차 초기화 (진행 보상 계산 기준)
        _, self._prev_ori_err = orientation_error_rotvec(tcp_R, self._goal_R)
        self._last_success = False

        obs = self._make_obs(self._q, self._tcp, self._goal, lpts, lradii)
        task_pos = self._task_position(self._tcp, self._tcp_R)
        info = {
            "goal": self._goal.copy(),
            "tcp":  self._tcp.copy(),
            "task_pos": task_pos.copy(),
            "ep_count": self._ep_count,
            "goal_mode": self.goal_mode,
        }
        if self.ros is not None:
            info["goal_world"] = (self._goal.astype(np.float64) + ROBOT1_WORLD).astype(
                np.float32
            )
            info["tcp_world"] = (self._tcp.astype(np.float64) + ROBOT1_WORLD).astype(
                np.float32
            )
            if self.goal_mode == "demo7_place":
                info["demo7_goal1_world"] = (
                    self._goal_g1.astype(np.float64) + ROBOT1_WORLD
                ).astype(np.float32)
                info["demo7_goal2_world"] = (
                    self._goal_g2.astype(np.float64) + ROBOT1_WORLD
                ).astype(np.float32)
        return obs, info

    def _is_q0_configuration_safe(self, q: np.ndarray) -> bool:
        """랜덤 초기 자세: 자기/외부 충돌 없음, 작업공간 내, 팔 도달 워크스페이스, 과제 TCP 박스, (옵션) 조작도."""
        tcp, tcp_R, _, lpts, lradii = self._fk(q)
        geom_pts, geom_radii = self._collision_geometry(tcp, tcp_R, lpts, lradii)
        D_surf = link_surface_distance_matrix(geom_pts, geom_radii)
        d_self = float(np.nanmin(D_surf))
        if d_self < max(self.q0_safe_threshold, self.q0_self_min_clearance):
            return False
        d_t1, d_t2, d_r2, d_fl = compute_ext_obstacle_dists(geom_pts, geom_radii)
        if min(d_t1, d_t2, d_r2, d_fl) <= self.q0_ext_clearance:
            return False
        # 작업 공간 경계 안쪽에서만 시작
        _, ws_viol = workspace_reward(
            geom_pts, collision_penalty=0.0, safety_weight=0.0, collision_tol=0.0
        )
        if ws_viol:
            return False
        shoulder = np.array([0.0, 0.0, _IK_BASE_Z], dtype=np.float64)
        r_tcp = float(np.linalg.norm(tcp.astype(np.float64) - shoulder))
        if r_tcp > min(_IK_ARM_MAX, RB3_730ES_MAX_REACH_M) + 0.03:
            return False
        if self.enforce_rb3_manual_limits and tcp_in_manual_singular_zone_xy(
            tcp.astype(np.float64),
            radius_m=self.singular_zone_radius_m,
            margin_m=self.singular_goal_margin_m,
        ):
            return False
        if self.q0_require_task_tcp_box:
            task_pos = self._task_position(tcp, tcp_R)
            if np.any(task_pos < _Q0_TCP_BOX_MIN) or np.any(task_pos > _Q0_TCP_BOX_MAX):
                return False
        if self.q0_min_manipulability > 0.0:
            if tcp_manipulability_mu(q, p_tcp=tcp) < self.q0_min_manipulability:
                return False
        return True

    def _sample_safe_start(self) -> np.ndarray:
        """충돌 없고 작업 공간 안인 랜덤 q (실패 시 HOME_Q)."""
        for _ in range(self.q0_sample_tries):
            q = self.rng.uniform(-np.pi, np.pi, 6).astype(np.float32)
            q = np.clip(q, JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1]).astype(np.float32)
            if self._is_q0_configuration_safe(q):
                return q
        return HOME_Q.copy()

    # ── step ──────────────────────────────────────────────────────────

    def step(self, action: np.ndarray) -> tuple:
        a = np.clip(action, -1.0, 1.0).astype(np.float32)
        a, demo7_base_turn_drive_action = self._apply_demo7_base_turn_action_bias(a)
        dq_cmd = self._process_action(a)
        # 관절한계 + (옵션) 설명서 하드 클립: 금지 TCP 구역으로는 Δq를 줄여 애초에 못 들어가게 함
        q_new, dq = self._clip_q_step_to_manual_workspace(self._q, dq_cmd)
        q_new, dq = self._clip_q_step_demo7_tool_z_cone(self._q, q_new)
        q_new, dq = self._clip_q_step_demo7_floor(self._q, q_new)
        q_new, dq = self._clip_q_step_demo7_external_collisions(self._q, q_new)

        # 액션 변화량 (smooth reward 계산용) — _dq_prev 업데이트 전에 저장
        dq_diff = dq - self._dq_prev

        # 궤적 duration = step_sleep: 컨트롤러가 다음 명령 시작 전에 정확히 끝냄
        # (0.9배 → 1.0배로 변경해 궤적이 끊기지 않고 부드럽게 연결됨)
        self._send_q(q_new, duration=self.step_sleep)
        self._q = self._get_q()

        # FK (tcp_R 포함)
        tcp, tcp_R, _, lpts, lradii = self._fk(self._q)
        self._tcp   = tcp
        self._tcp_R = tcp_R
        geom_pts, geom_radii = self._collision_geometry(tcp, tcp_R, lpts, lradii)
        task_pos = self._task_position(tcp, tcp_R)

        self._step_count += 1
        self._dq_prev = dq.copy()

        # moving 모드: 방향 목표 갱신 (step_sleep 간격)
        self._step_goal_orientation(self.step_sleep)

        # ── 외부 장애물 거리: PLACE safe-region 보상과 충돌 보상 둘 다 사용 ──
        d_t1, d_t2, d_r2, d_fl = compute_ext_obstacle_dists(geom_pts, geom_radii)
        # ── 위치 진행 보상 ──────────────────────────────────────────
        dist       = self._tcp_goal_distance_m(self._goal, tcp, tcp_R)
        r_demo7_final_progress = 0.0
        r_demo7_base_heading = 0.0
        r_demo7_base_heading_state = 0.0
        r_demo7_base_turn = 0.0
        r_demo7_base_turn_state = 0.0
        r_demo7_sector_exit = 0.0
        r_demo7_robot2_clearance = 0.0
        r_demo7_final_xy_progress = 0.0
        r_demo7_final_x_progress = 0.0
        r_demo7_final_y_progress = 0.0
        r_demo7_final_z_progress = 0.0
        r_demo7_final_near = 0.0
        r_demo7_axis_align = 0.0
        r_demo7_endpoint_align = 0.0
        r_demo7_wrist3 = 0.0
        base_turn_progress = 0.0
        carried_axis_x_align = 1.0
        endpoint_dist = 0.0
        if self.goal_mode == "demo7_place":
            base_turn_progress = self._demo7_base_turn_progress(float(self._q[0]))
            carried_axis_x_align = self._carried_axis_x_align(tcp_R)
            endpoint_dist = self._demo7_endpoint_pair_dist(tcp, tcp_R)
            (
                _demo7_tool_z_center,
                demo7_tool_z_cone_deg,
                demo7_tool_z_max_sky_dot,
                demo7_tool_z_relax_scale,
            ) = self._demo7_tool_z_constraint_params(self._q)
            demo7_tool_z_angle_deg = self._demo7_tool_z_angle_deg(
                tcp_R, _demo7_tool_z_center
            )
            demo7_tool_z_sky_dot = self._tcp_tool_z_sky_dot(tcp_R)
        else:
            demo7_tool_z_cone_deg = 0.0
            demo7_tool_z_max_sky_dot = 0.0
            demo7_tool_z_relax_scale = 0.0
            demo7_tool_z_angle_deg = 0.0
            demo7_tool_z_sky_dot = 0.0

        if self.goal_mode == "demo7_place" and self._demo7_phase == "sector_exit":
            sector_exit_score = self._demo7_sector_exit_score(task_pos)
            r_demo7_sector_exit = self.progress_weight * (
                sector_exit_score - self._demo7_prev_sector_exit_score
            )
            self._demo7_prev_sector_exit_score = sector_exit_score
            r_progress = (
                self.progress_weight
                * self.demo7_final_progress_multiplier
                * (self._prev_dist - dist)
            )
            self._prev_dist = dist
        elif self.goal_mode == "demo7_place" and self._demo7_phase == "base_turn":
            # PLACE는 모든 단계에서 초록공(G2) 접근을 학습한다.
            # base_turn은 경로 보조일 뿐, 목표 접근 보상을 끊지 않는다.
            r_progress = (
                self.progress_weight
                * self.demo7_final_progress_multiplier
                * (self._prev_dist - dist)
            )
            self._prev_dist = dist
        elif self.goal_mode == "demo7_place" and self._demo7_phase == "safe_region":
            safe_score = self._demo7_safe_region_score(task_pos, d_r2)
            r_progress = self.progress_weight * (
                safe_score - self._demo7_prev_safe_score
            )
            self._demo7_prev_safe_score = safe_score
            if self.demo7_safe_final_progress_weight > 0.0:
                r_demo7_final_progress = (
                    self.progress_weight
                    * self.demo7_safe_final_progress_weight
                    * (self._prev_dist - dist)
                )
                self._prev_dist = dist
        else:
            progress_mult = (
                self.demo7_final_progress_multiplier
                if self.goal_mode == "demo7_place" and self._demo7_phase == "final"
                else 1.0
            )
            r_progress = self.progress_weight * progress_mult * (self._prev_dist - dist)
            self._prev_dist = dist
            if self.goal_mode == "demo7_place" and self._demo7_phase == "final":
                goal64 = self._goal_g2.astype(np.float64)
                task64 = task_pos.astype(np.float64)
                xy_dist = float(np.linalg.norm(goal64[:2] - task64[:2]))
                x_abs = float(abs(float(goal64[0]) - float(task64[0])))
                y_abs = float(abs(float(goal64[1]) - float(task64[1])))
                z_abs = float(abs(float(goal64[2]) - float(task64[2])))
                if self.demo7_final_xy_progress_multiplier > 0.0:
                    r_demo7_final_xy_progress = (
                        self.progress_weight
                        * self.demo7_final_xy_progress_multiplier
                        * (self._demo7_prev_final_xy_dist - xy_dist)
                    )
                if self.demo7_final_x_progress_multiplier > 0.0:
                    r_demo7_final_x_progress = (
                        self.progress_weight
                        * self.demo7_final_x_progress_multiplier
                        * (self._demo7_prev_final_x_abs - x_abs)
                    )
                if self.demo7_final_y_progress_multiplier > 0.0:
                    r_demo7_final_y_progress = (
                        self.progress_weight
                        * self.demo7_final_y_progress_multiplier
                        * (self._demo7_prev_final_y_abs - y_abs)
                    )
                if self.demo7_final_z_progress_multiplier > 0.0:
                    r_demo7_final_z_progress = (
                        self.progress_weight
                        * self.demo7_final_z_progress_multiplier
                        * (self._demo7_prev_final_z_abs - z_abs)
                    )
                self._demo7_prev_final_x_abs = x_abs
                self._demo7_prev_final_y_abs = y_abs
                self._demo7_prev_final_xy_dist = xy_dist
                self._demo7_prev_final_z_abs = z_abs
                near_score = self._demo7_final_near_score(dist)
                r_demo7_final_near = self.demo7_final_near_bonus * (
                    near_score - self._demo7_prev_final_near_score
                )
                self._demo7_prev_final_near_score = near_score
                if self.demo7_endpoint_align_weight > 0.0:
                    r_demo7_endpoint_align = self.demo7_endpoint_align_weight * (
                        self._demo7_prev_endpoint_dist - endpoint_dist
                    )
                self._demo7_prev_endpoint_dist = endpoint_dist
        if self.goal_mode == "demo7_place" and self.demo7_base_heading_weight > 0.0:
            base_heading_err = self._demo7_base_heading_error(task_pos, self._goal_g2)
            r_demo7_base_heading = self.demo7_base_heading_weight * (
                self._demo7_prev_base_heading_err - base_heading_err
            )
            self._demo7_prev_base_heading_err = base_heading_err
            if self.demo7_base_heading_penalty_weight > 0.0:
                r_demo7_base_heading_state = (
                    -self.demo7_base_heading_penalty_weight
                    * base_heading_err
                    / float(np.pi)
                )
        if (
            self.goal_mode == "demo7_place"
            and self._demo7_phase == "base_turn"
            and self.demo7_base_turn_weight > 0.0
        ):
            r_demo7_base_turn = self.demo7_base_turn_weight * (
                base_turn_progress - self._demo7_prev_base_turn_progress
            )
            self._demo7_prev_base_turn_progress = base_turn_progress
            if self.demo7_base_turn_penalty_weight > 0.0:
                r_demo7_base_turn_state = (
                    self.demo7_base_turn_penalty_weight
                    * (base_turn_progress / self.demo7_base_turn_target_rad - 1.0)
                )
        if self.goal_mode == "demo7_place" and self.demo7_robot2_clearance_weight > 0.0:
            margin = max(self.demo7_robot2_clearance_margin_m, 1e-6)
            if float(d_r2) < margin:
                r_demo7_robot2_clearance = -self.demo7_robot2_clearance_weight * (
                    (margin - float(d_r2)) / margin
                )
        if self.goal_mode == "demo7_place" and self.demo7_carried_axis_align_weight > 0.0:
            near_scale = float(
                np.clip(
                    1.0 - dist / max(self.demo7_carried_axis_align_radius_m, 1e-6),
                    0.0,
                    1.0,
                )
            )
            r_demo7_axis_align = (
                self.demo7_carried_axis_align_weight
                * near_scale
                * (carried_axis_x_align - 1.0)
            )

        # ── demo7_place 보상 설계 (goal_mode=demo7_place) ─────────
        #   safe_region 단계: 고정 waypoint 없이 robot2 반대쪽/높이/거리 조건 개선을 보상.
        #   final 단계: G2 거리 progress + 성공/빠른 도착 보상.
        r_demo7_fast = 0.0
        r_demo7_dist = 0.0
        r_demo7_safe_region = 0.0
        r_demo7_base_turn_phase = 0.0
        r_demo7_sector_exit_phase = 0.0
        forbidden_start_robot2_gap = self._demo7_task_xy_in_forbidden_start_robot2_gap(task_pos)
        forbidden_sector = self._demo7_task_xy_in_forbidden_sector(task_pos)
        r_demo7_forbid_sector = (
            -self.demo7_forbid_sector_penalty if forbidden_sector else 0.0
        )
        if self.goal_mode == "demo7_place":
            if self.demo7_dist_shaping_weight > 0.0 and self._demo7_phase != "base_turn":
                r_demo7_dist = -self.demo7_dist_shaping_weight * dist

        # ── 위치 / 자세 성공 ─────────────────────────────────────
        success_pos = dist < self.tol_pos
        if (
            self.goal_mode == "demo7_place"
            and self.demo7_carried_axis_success_dot > 0.0
        ):
            success_pos = success_pos and (
                carried_axis_x_align >= self.demo7_carried_axis_success_dot
            )
        if self.goal_mode == "demo7_place" and self.demo7_endpoint_success_tol_m > 0.0:
            success_pos = success_pos and (endpoint_dist <= self.demo7_endpoint_success_tol_m)
        _, ori_err = orientation_error_rotvec(tcp_R, self._goal_R)
        if self.goal_mode == "demo7_place":
            if (
                self._demo7_phase == "sector_exit"
                and self._demo7_sector_exit_reached(task_pos)
                and (
                    self.demo7_base_turn_drive_min_robot2_clearance_m <= 0.0
                    or float(d_r2) >= self.demo7_base_turn_drive_min_robot2_clearance_m
                )
            ):
                r_demo7_sector_exit_phase = self.demo7_sector_exit_bonus
                self._demo7_phase = "base_turn"
                self._demo7_start_base_q = float(self._q[0])
                self._demo7_prev_base_turn_progress = self._demo7_base_turn_progress(
                    float(self._q[0])
                )
                self._prev_dist = dist
                success_pos = False
            elif (
                self._demo7_phase == "base_turn"
                and base_turn_progress >= self.demo7_base_turn_phase_until_rad
            ):
                r_demo7_base_turn_phase = self.demo7_base_turn_phase_bonus
                # 충분히 돌아섰으면 바로 G2 접근 phase로 간다.
                # safe_region gate를 한 번 더 두면 회전 후에도 목표 접근 보상이 지연될 수 있다.
                self._demo7_phase = "final"
                dist = self._tcp_goal_distance_m(self._goal, tcp, tcp_R)
                self._prev_dist = dist
                self._demo7_prev_final_xy_dist = float(
                    np.linalg.norm(
                        self._goal_g2[:2].astype(np.float64)
                        - task_pos[:2].astype(np.float64)
                    )
                )
                self._demo7_prev_final_x_abs = float(
                    abs(float(self._goal_g2[0]) - float(task_pos[0]))
                )
                self._demo7_prev_final_y_abs = float(
                    abs(float(self._goal_g2[1]) - float(task_pos[1]))
                )
                self._demo7_prev_final_z_abs = float(
                    abs(float(self._goal_g2[2]) - float(task_pos[2]))
                )
                self._demo7_prev_final_near_score = self._demo7_final_near_score(dist)
                self._demo7_prev_endpoint_dist = endpoint_dist
                success_pos = False
            elif (
                self._demo7_phase == "safe_region"
                and self._demo7_safe_region_reached(task_pos, d_r2)
            ):
                # 안전 영역 통과: 에피소드는 끝내지 않고 최종 G2 거리 progress로 전환한다.
                r_demo7_safe_region = self.demo7_safe_region_bonus
                self._demo7_phase = "final"
                self._goal[:] = self._goal_g2
                self._goal_R = self._goal_R_g2.copy()
                dist = self._tcp_goal_distance_m(self._goal, tcp, tcp_R)
                self._prev_dist = dist
                self._demo7_prev_final_xy_dist = float(
                    np.linalg.norm(
                        self._goal_g2[:2].astype(np.float64)
                        - task_pos[:2].astype(np.float64)
                    )
                )
                self._demo7_prev_final_x_abs = float(
                    abs(float(self._goal_g2[0]) - float(task_pos[0]))
                )
                self._demo7_prev_final_y_abs = float(
                    abs(float(self._goal_g2[1]) - float(task_pos[1]))
                )
                self._demo7_prev_final_z_abs = float(
                    abs(float(self._goal_g2[2]) - float(task_pos[2]))
                )
                self._demo7_prev_final_near_score = self._demo7_final_near_score(dist)
                self._demo7_prev_endpoint_dist = endpoint_dist
                success_pos = dist < self.tol_pos
            elif self._demo7_phase == "safe_region":
                success_pos = False
            success_pose = success_pos
        else:
            success_pose = success_pos and (ori_err < self.tol_ori)
        # 성공 보너스·에피소드 종료: 위치+방향 동시 만족 시에만
        r_success = self.success_bonus if success_pose else 0.0
        if (
            self.goal_mode == "demo7_place"
            and success_pose
            and self.demo7_success_time_bonus_scale > 0.0
        ):
            msf = float(max(self.max_steps, 1))
            r_demo7_fast = self.demo7_success_time_bonus_scale * float(
                self.max_steps - self._step_count
            ) / msf

        # ── 방향(orientation) 진행 보상 (demo7_place 는 원추 스텝 제한으로 대체) ──
        if self.goal_mode != "demo7_place" and self.ori_progress_weight > 0.0:
            r_ori = self.ori_progress_weight * (self._prev_ori_err - ori_err)
        else:
            r_ori = 0.0
        self._prev_ori_err = ori_err

        # ── 액션 정규화 보상 (부드러운 동작 유도) ────────────────
        r_smooth = -self.action_smooth_weight * float(np.sum(dq_diff ** 2))
        r_l2     = -self.action_l2_weight     * float(np.sum(a ** 2))
        if self.goal_mode == "demo7_place":
            wrist3_dev = self._angle_abs_err(float(self._q[5]), self._demo7_start_wrist3_q)
            r_demo7_wrist3 = -(
                self.demo7_wrist3_step_weight * float(dq[5] ** 2)
                + self.demo7_wrist3_deviation_weight * float((wrist3_dev / np.pi) ** 2)
            )

        # ── 자기 충돌 패널티 ──────────────────────────────────────
        r_self, self_coll = self._self_coll_reward(geom_pts, geom_radii)

        # ── 외부 장애물 충돌 패널티 ───────────────────────────────
        r_ext, ext_coll = ext_safety_reward(
            d_t1, d_t2, d_r2, d_fl,
            collision_penalty=self.ext_collision_penalty,
            safety_weight=self.ext_safety_weight,
            collision_tol=self.ext_coll_tol,
        )

        # ── 바닥 최저 높이 제한 패널티 ─────────────────────────────
        # PLACE는 TCP가 아니라 그리퍼/웨더스트립 포함 collision geometry의 d_floor를 기준으로 본다.
        tcp_z          = float(tcp[2])
        z_hard = self.tcp_min_z - self.tcp_floor_terminate_margin
        if self.goal_mode == "demo7_place":
            payload_pts, payload_radii = self._carried_collision_points(tcp, tcp_R)
            if len(payload_pts) == 0:
                payload_pts = np.asarray([task_pos], dtype=np.float32)
                payload_radii = np.zeros(1, dtype=np.float32)
            payload_min_z = float(
                np.min(payload_pts[:, 2].astype(np.float64) - payload_radii.astype(np.float64))
            )
            tcp_floor_coll = payload_min_z < float(self.tcp_min_z)
            floor_soft_depth = max(
                0.0,
                float(self.tcp_min_z + self.tcp_floor_margin) - payload_min_z,
            )
        else:
            tcp_floor_coll = tcp_z < z_hard
            floor_soft_depth = max(0.0, float(self.tcp_min_z + self.tcp_floor_margin) - tcp_z)
        if tcp_floor_coll:
            r_tcp_floor = -self.tcp_floor_penalty
        elif floor_soft_depth > 0.0:
            r_tcp_floor = -self.tcp_floor_weight * floor_soft_depth
        else:
            r_tcp_floor = 0.0

        # ── 물리적 작업 공간 경계 패널티 (링크 전체 검사) ─────────
        r_ws, ws_coll = workspace_reward(
            geom_pts,
            collision_penalty=self.ws_collision_penalty,
            safety_weight=self.ws_safety_weight,
            collision_tol=self.ws_coll_tol,
        )

        # ── 특이점 근처: μ = sqrt(det(JJ^T)) 가 작을수록 페널티 ──
        mu = float(tcp_manipulability_mu(self._q, p_tcp=tcp))
        if mu < self.singularity_mu_soft:
            d_mu = self.singularity_mu_soft - mu
            r_sing = -self.singularity_weight * (d_mu / self.singularity_mu_soft) ** 2
        else:
            r_sing = 0.0

        # ── 설명서 1.7 Area A (기준축 주변 r≤150 mm) ─────────────────
        if self.enforce_rb3_manual_limits:
            r_area_a, area_a_hard = singular_zone_tcp_reward(
                tcp,
                radius_m=self.singular_zone_radius_m,
                collision_penalty=self.singular_zone_penalty,
                safety_weight=self.singular_zone_weight,
                soft_margin_m=self.singular_zone_soft_margin_m,
            )
        else:
            r_area_a, area_a_hard = 0.0, False

        # ── 설명서 1.8 가반 (질량>0 일 때만 검사) ───────────────────
        payload_hard = False
        if self.enforce_rb3_manual_limits and self.tcp_payload_mass_kg > 1e-6:
            m_allow = rb3_730es_max_payload_kg(self.tcp_payload_cog_offset_m)
            if self.tcp_payload_mass_kg > m_allow + 1e-4:
                payload_hard = True
        r_payload = -self.payload_violation_penalty if payload_hard else 0.0

        r_time = 0.0
        if self.goal_mode == "demo7_place" and self.time_penalty_weight > 0.0:
            r_time = -self.time_penalty_weight

        reward = (r_progress + r_success + r_ori
                  + r_self + r_ext + r_tcp_floor + r_ws + r_sing
                  + r_area_a + r_payload
                  + r_smooth + r_l2 + r_time
                  + r_demo7_fast + r_demo7_dist + r_demo7_safe_region
                  + r_demo7_base_turn_phase + r_demo7_sector_exit_phase
                  + r_demo7_final_progress
                  + r_demo7_final_xy_progress
                  + r_demo7_final_x_progress + r_demo7_final_y_progress
                  + r_demo7_final_z_progress
                  + r_demo7_final_near
                  + r_demo7_axis_align
                  + r_demo7_endpoint_align
                  + r_demo7_wrist3
                  + r_demo7_sector_exit
                  + r_demo7_base_heading + r_demo7_base_heading_state
                  + r_demo7_base_turn + r_demo7_base_turn_state
                  + r_demo7_robot2_clearance
                  + r_demo7_forbid_sector)

        # ── 종료 조건 ───────────────────────────────────────────
        # ext_coll: terminate_on_ext_coll=True 일 때만 외부 하드 충돌로 종료 (train 기본은 False)
        terminated = (
            success_pose
            or (self_coll and self.terminate_on_self_coll)
            or (tcp_floor_coll and self.terminate_on_tcp_floor)
            or (ws_coll and self.terminate_on_ws_coll)
            or (ext_coll and self.terminate_on_ext_coll)
            or (self.enforce_rb3_manual_limits and area_a_hard and self.terminate_on_singular_zone)
            or (self.enforce_rb3_manual_limits and payload_hard and self.terminate_on_payload_violation)
        )
        truncated   = (not terminated) and (self._step_count >= self.max_steps)

        # 에피소드 종료 원인 (TB/print 디버깅용, Gazebo 일시정지로 "멈춘 것처럼" 보일 때 확인)
        if truncated:
            term_reason = "truncated"
        elif success_pose:
            term_reason = "success_pose"
        elif tcp_floor_coll and self.terminate_on_tcp_floor:
            term_reason = "tcp_floor"
        elif ws_coll and self.terminate_on_ws_coll:
            term_reason = "ws_coll"
        elif self_coll and self.terminate_on_self_coll:
            term_reason = "self_coll"
        elif ext_coll and self.terminate_on_ext_coll:
            term_reason = "ext_coll"
        elif self.enforce_rb3_manual_limits and area_a_hard and self.terminate_on_singular_zone:
            term_reason = "singular_zone_a"
        elif self.enforce_rb3_manual_limits and payload_hard and self.terminate_on_payload_violation:
            term_reason = "payload_violation"
        elif terminated:
            term_reason = "unknown"
        else:
            term_reason = ""

        # 성공 기록 (위치+방향 동시 만족)
        self._last_success = success_pose

        # Gazebo physics 일시정지 (에피소드 종료 시)
        if (terminated or truncated) and self.ros is not None:
            try:
                self.ros.pause_physics()
            except Exception:
                pass

        obs  = self._make_obs(self._q, tcp, self._goal, lpts, lradii)
        info = {
            "dist_pos":          dist,
            "ori_err":           ori_err,
            "success_pos":       success_pos,
            "success_pose":      success_pose,
            "task_pos":          task_pos.copy(),
            "carried_min_clearance": min(d_t1, d_t2, d_r2, d_fl),
            "self_collision":    self_coll,
            "ext_collision":     ext_coll,
            "ws_collision":      ws_coll,
            "d_table1":          d_t1,
            "d_table2":          d_t2,
            "d_robot2":          d_r2,
            "d_floor":           d_fl,
            "r_progress":        r_progress,
            "r_success":         r_success,
            "r_ori":             r_ori,
            "r_self":            r_self,
            "r_ext":             r_ext,
            "r_tcp_floor":       r_tcp_floor,
            "r_ws":              r_ws,
            "r_smooth":          r_smooth,
            "manipulability_mu": mu,
            "r_singularity":     r_sing,
            "r_area_a":          r_area_a,
            "area_a_hard":       area_a_hard,
            "r_payload":         r_payload,
            "payload_hard":      payload_hard,
            "r_time":            r_time,
            "r_demo7_fast":     r_demo7_fast,
            "r_demo7_dist":     r_demo7_dist,
            "r_demo7_safe_region": r_demo7_safe_region,
            "r_demo7_base_turn_phase": r_demo7_base_turn_phase,
            "r_demo7_sector_exit_phase": r_demo7_sector_exit_phase,
            "r_demo7_final_progress": r_demo7_final_progress,
            "r_demo7_final_xy_progress": r_demo7_final_xy_progress,
            "r_demo7_final_x_progress": r_demo7_final_x_progress,
            "r_demo7_final_y_progress": r_demo7_final_y_progress,
            "r_demo7_final_z_progress": r_demo7_final_z_progress,
            "r_demo7_final_near": r_demo7_final_near,
            "r_demo7_axis_align": r_demo7_axis_align,
            "demo7_carried_axis_x_align": carried_axis_x_align,
            "r_demo7_endpoint_align": r_demo7_endpoint_align,
            "demo7_endpoint_pair_dist": endpoint_dist,
            "r_demo7_wrist3": r_demo7_wrist3,
            "demo7_wrist3_dev_deg": np.degrees(
                self._angle_abs_err(float(self._q[5]), self._demo7_start_wrist3_q)
            ),
            "r_demo7_sector_exit": r_demo7_sector_exit,
            "r_demo7_base_heading": r_demo7_base_heading,
            "r_demo7_base_heading_state": r_demo7_base_heading_state,
            "r_demo7_base_turn": r_demo7_base_turn,
            "r_demo7_base_turn_state": r_demo7_base_turn_state,
            "r_demo7_robot2_clearance": r_demo7_robot2_clearance,
            "r_demo7_forbid_sector": r_demo7_forbid_sector,
            "demo7_base_turn_drive_action": demo7_base_turn_drive_action,
            "demo7_forbidden_sector": forbidden_sector,
            "demo7_forbidden_start_robot2_gap": forbidden_start_robot2_gap,
            "demo7_phase":      self._demo7_phase,
            "demo7_tool_z_relax_scale": demo7_tool_z_relax_scale,
            "demo7_tool_z_angle_deg": demo7_tool_z_angle_deg,
            "demo7_tool_z_cone_deg": demo7_tool_z_cone_deg,
            "demo7_tool_z_sky_dot": demo7_tool_z_sky_dot,
            "demo7_tool_z_max_sky_dot": demo7_tool_z_max_sky_dot,
            "goal_mode":         self.goal_mode,
            # Gazebo/제어 1:1이면 ≈에피소드 실시간(초); PLACE는 도착 시간 개선에 참고
            "ep_elapsed_s":     float(self._step_count) * float(self.step_sleep),
            "tcp_z":             tcp_z,
            "tcp_floor_coll":    tcp_floor_coll,
            "term_success":      success_pose,
            "term_self_coll":    self_coll,
            "term_ext_coll":     ext_coll,
            "term_tcp_floor":    tcp_floor_coll and self.terminate_on_tcp_floor,
            "term_ws_coll":      ws_coll,
            "term_truncated":    truncated,
            "term_reason":       term_reason,
        }

        return obs, float(reward), terminated, truncated, info

    # ── render / close ────────────────────────────────────────────────

    def render(self):
        pass

    def close(self):
        pass

    # ── 공개 유틸 ─────────────────────────────────────────────────────

    def sr_pos_mean(self) -> float:
        """최근 sr_window 에피소드 성공률."""
        if not self._sr_buf:
            return 0.0
        return float(np.mean(list(self._sr_buf)))

    def curriculum_phase(self) -> int:
        """현재 커리큘럼 단계 (0,1,2)."""
        return self._curr_phase
