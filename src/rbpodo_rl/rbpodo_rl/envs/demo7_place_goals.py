"""
demo7_pick_and_place.py 와 동기화한 플레이스 TCP (FK = 로봇1 link0 기준).

- 목표1 (빨간 구): **thong XY 중심 + 상면 위 Z** — ``thong_place_waypoint_mm_deg_temp()`` (임시 출발 TCP).
  회전은 MoveL 오일러가 아니라 **툴 z를 테이블·아래 쪽**으로 두는 직교 ``R`` (구에 닿되 아래를 향함).
  에피소드 시작 관절: ``demo7_place_episode_start_q_at_g1`` — **시뮬 RL의 G1 FK** ``_goal_g1``
  (thong)에 TCP 위치 IK를 맞추고, 실기에서 찍은 각은 **시드**로만 쓴다. 같은 관절값이라도
  실기 베이스·월드·thong 배치가 ``scene_obstacles``/URDF FK와 다르면 시뮬에서 반대 테이블
  쪽으로 보일 수 있음 → ``demo7_tcp_goal_offset``·Gazebo 월드·AABB 동기.
  후보 IK 해 중 **외부 장애물·자기·작업공간** 클리어런스와 **툴 z 하늘 각**을 만족하는 것을 우선.
  다른 ``q0`` 는 ``RobotReachEnv(..., demo7_place_q0=...)`` 로 덮어쓴다.
- 목표2 (초록 구): **웨더스트립 중심** place_down — y-jig 상면 + 웨더스트립 반지름 높이.
  RL은 TCP가 아니라 TCP 아래 그리퍼 끝(웨더스트립 중심)이 이 점에 닿도록 학습한다.

MoveL [x,y,z mm, rx,ry,rz deg] → TCP [m] + R (scipy euler 'xyz').
실기/시뮬 원점 보정: RobotReachEnv.demo7_tcp_goal_offset

방향 제한: TCP z축(툴 접근축, R[:,2])을 “테이블1(+FK y)·아래” 쪽 원추 안으로 clamp
  → 하늘(+z) 쪽으로 플랜지가 서는 비현실 목표 방지 (~45° 범위).
"""
from __future__ import annotations

import logging

import numpy as np
from scipy.spatial.transform import Rotation as RSci

from .scene_obstacles import (
    thong_place_waypoint_mm_deg_temp,
    y4_pair_place_approach_mm_deg_from_sim_aabb,
    Y4_025_MAX,
    Y4_075_MAX,
    THONG_MIN,
    THONG_MAX,
    compute_ext_obstacle_dists,
    workspace_reward,
)

# 데모 ``HOME_POINT_MM_DEG`` 와 동일 숫자 유지 (``demo7_pick_and_place`` 와 수동 동기)
HOME_POINT_MM_DEG = [-243.4, -5.92, 344.64, -180.00, 0.0, 89.96]

# RL 빨간 구(G1) = thong 중심 MoveL (``demo7_pick_and_place.PLACE_WAYPOINT_MM_DEG`` 와 동일 의미)
PLACE_G1_THONG_TCP_MM_DEG = thong_place_waypoint_mm_deg_temp()

# PLACE 에피소드 시작 관절 [deg] — 실기 base..wrist3 순, 빨간 구 근처 자세 확인값
DEMO7_PLACE_EPISODE_START_Q_DEG = np.array(
    [107.86, -27.89, -18.38, -7.45, -131.13, -179.91], dtype=np.float64
)

# ``single_robot_env._DEMO7_G1_IK_SEED_DELTAS`` 와 동일 의미: 기록 q 주변 IK 시드
_PLACE_G1_IK_SEED_DELTAS = np.array(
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


def _tcp_tool_z_up_dot_fk(q: np.ndarray) -> float:
    """TCP 툴 z축과 FK +Z(하늘) 내적. 크면 위를 향함."""
    from .robot_fk_rb3 import fk_full

    T = fk_full(np.asarray(q, dtype=np.float64).reshape(6))[0]
    z = T[:3, 2].astype(np.float64).reshape(3)
    zn = float(np.linalg.norm(z))
    z = z / max(zn, 1e-12)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return float(np.dot(z, up))


def _task_pos_from_T(
    T: np.ndarray,
    *,
    gripper_length_m: float,
    gripper_axis_sign: float,
) -> np.ndarray:
    """TCP 아래 gripper_length_m 지점(웨더스트립 grasp point) FK 위치."""
    T = np.asarray(T, dtype=np.float64).reshape(4, 4)
    tcp = T[:3, 3].astype(np.float64)
    z = T[:3, 2].astype(np.float64)
    z = z / max(float(np.linalg.norm(z)), 1e-12)
    return tcp + float(gripper_axis_sign) * z * float(gripper_length_m)


def _augmented_collision_geometry_for_carried(
    joints: np.ndarray,
    T: np.ndarray,
    *,
    gripper_length_m: float,
    gripper_radius_m: float,
    gripper_axis_sign: float,
    carried_length_m: float,
    carried_radius_m: float,
    carried_sag_m: float,
    carried_axis_index: int,
    carried_axis_sign: float,
) -> tuple[np.ndarray, np.ndarray]:
    """로봇 링크 대표점 + 그리퍼 + 중앙을 잡아 양끝이 처지는 40cm 웨더스트립 대표점."""
    from .robot_fk_rb3 import link_collision_points

    lpts, lradii = link_collision_points(joints)
    pts: list[np.ndarray] = []
    radii: list[float] = []
    T = np.asarray(T, dtype=np.float64).reshape(4, 4)
    tcp = T[:3, 3].astype(np.float64)
    z = T[:3, 2].astype(np.float64)
    z = z / max(float(np.linalg.norm(z)), 1e-12)
    g_axis = float(gripper_axis_sign) * z

    if gripper_length_m > 1e-12 and gripper_radius_m > 1e-12:
        for frac in (0.5, 1.0):
            pts.append(tcp + g_axis * float(gripper_length_m) * frac)
            radii.append(float(gripper_radius_m))

    if carried_length_m > 1e-12 and carried_radius_m > 1e-12:
        tip = _task_pos_from_T(
            T,
            gripper_length_m=gripper_length_m,
            gripper_axis_sign=gripper_axis_sign,
        )
        idx = int(np.clip(int(carried_axis_index), 0, 2))
        axis = T[:3, idx].astype(np.float64)
        axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
        axis *= float(carried_axis_sign)
        half = 0.5 * float(carried_length_m)
        sag = float(max(0.0, carried_sag_m))
        down_fk = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        for s in np.linspace(-half, half, 9):
            if abs(float(s)) < 1e-9:
                continue
            sag_m = sag * (abs(float(s)) / max(half, 1e-12)) ** 2
            pts.append(tip + axis * float(s) + down_fk * sag_m)
            radii.append(float(carried_radius_m))

    if not pts:
        return lpts, lradii
    return (
        np.concatenate([lpts.astype(np.float32), np.asarray(pts, dtype=np.float32)], axis=0),
        np.concatenate([lradii.astype(np.float32), np.asarray(radii, dtype=np.float32)], axis=0),
    )


def _demo7_q_start_obstacle_ok(
    q: np.ndarray,
    *,
    ext_clearance_m: float,
    self_min_clearance_m: float,
    gripper_length_m: float = 0.0,
    gripper_radius_m: float = 0.0,
    gripper_axis_sign: float = 1.0,
    carried_length_m: float = 0.0,
    carried_radius_m: float = 0.0,
    carried_sag_m: float = 0.0,
    carried_axis_index: int = 0,
    carried_axis_sign: float = 1.0,
) -> tuple[bool, float]:
    """외부 AABB·바닥·로봇2 + 자기 + 작업공간. Returns (통과, 여유 스칼라)."""
    from .robot_fk_rb3 import fk_full, link_surface_distance_matrix

    qv = np.asarray(q, dtype=np.float64).reshape(6)
    T, joints, _, _ = fk_full(qv)
    lpts, lradii = _augmented_collision_geometry_for_carried(
        joints,
        T,
        gripper_length_m=gripper_length_m,
        gripper_radius_m=gripper_radius_m,
        gripper_axis_sign=gripper_axis_sign,
        carried_length_m=carried_length_m,
        carried_radius_m=carried_radius_m,
        carried_sag_m=carried_sag_m,
        carried_axis_index=carried_axis_index,
        carried_axis_sign=carried_axis_sign,
    )
    D_surf = link_surface_distance_matrix(lpts, lradii)
    d_self = float(np.nanmin(D_surf))
    d_t1, d_t2, d_r2, d_fl = compute_ext_obstacle_dists(lpts, lradii)
    d_ext_min = min(d_t1, d_t2, d_r2, d_fl)
    _, ws_viol = workspace_reward(
        lpts.astype(np.float32),
        collision_penalty=0.0,
        safety_weight=0.0,
        collision_tol=0.0,
    )
    m_ext = d_ext_min - float(ext_clearance_m)
    m_self = d_self - float(self_min_clearance_m)
    margin = min(m_ext, m_self)
    # 시작 후보 필터는 하드 충돌만 막고, soft self-clearance는 정렬 우선순위에만 반영한다.
    # 40cm 웨더스트립 대표점이 붙으면 q0_self_min_clearance보다 가까운 정상 grasp 자세가 나올 수 있다.
    ok = (
        d_self >= -0.005
        and d_ext_min > float(ext_clearance_m)
        and not ws_viol
    )
    if ws_viol:
        margin = -1.0
    return ok, float(margin)


def demo7_place_episode_start_q_at_g1(
    *,
    g1_fk: np.ndarray,
    facing: str = "table2",
    recorded_joint_deg: np.ndarray | None = None,
    ext_clearance_m: float = 0.022,
    self_min_clearance_m: float = 0.035,
    max_tool_z_up_dot: float = 0.12,
    gripper_length_m: float = 0.0,
    gripper_radius_m: float = 0.0,
    gripper_axis_sign: float = 1.0,
    carried_length_m: float = 0.0,
    carried_radius_m: float = 0.0,
    carried_sag_m: float = 0.0,
    carried_axis_index: int = 0,
    carried_axis_sign: float = 1.0,
) -> np.ndarray:
    """시뮬 RL G1 FK(thong)에 그리퍼 끝을 맞추는 시작 관절 [rad]×6.

    실기에서 찍은 각은 **시드**로만 사용한다. FK/월드가 실기와 다르면 같은 숫자여도
    시뮬에서 다른 테이블을 향하는 것처럼 보일 수 있음.

    여러 IK 후보 중 **책상·로봇2·바닥 외부 거리**, **자기 충돌**, **작업공간**, **툴 z 하늘**
    를 만족하는 해를 우선하고, 그다음 ``facing`` 에 따라 어깨/팔꿈치 ``y`` 분기를 고른다.
    """
    from .robot_fk_rb3 import fk_full, JOINT_LIMITS, solve_tcp_position_ik_dls
    from .ros2_interface import HOME_Q

    log = logging.getLogger(__name__)
    lo = JOINT_LIMITS[:, 0].astype(np.float64)
    hi = JOINT_LIMITS[:, 1].astype(np.float64)
    lo32 = lo.astype(np.float32)
    hi32 = hi.astype(np.float32)
    p_g1 = np.asarray(g1_fk, dtype=np.float64).reshape(3)
    tool_z = DEFAULT_TOOL_Z_CENTER_FK.astype(np.float64).reshape(3)
    tool_z = tool_z / max(float(np.linalg.norm(tool_z)), 1e-12)
    p_tcp_target = p_g1 - float(gripper_axis_sign) * tool_z * float(gripper_length_m)

    fac = str(facing).lower().strip()
    if fac not in ("table1", "table2"):
        raise ValueError(f"facing must be 'table1'|'table2', got {facing!r}")
    want_table2 = fac == "table2"

    deg = (
        DEMO7_PLACE_EPISODE_START_Q_DEG
        if recorded_joint_deg is None
        else np.asarray(recorded_joint_deg, dtype=np.float64).reshape(6)
    )
    q_rec = np.clip(np.radians(deg), lo, hi)

    pi = float(np.pi)
    seeds: list[np.ndarray] = [
        q_rec,
        np.clip(q_rec + np.array([pi, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64), lo, hi),
        np.clip(q_rec - np.array([pi, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64), lo, hi),
    ]
    for row in _PLACE_G1_IK_SEED_DELTAS:
        seeds.append(np.clip(q_rec + row, lo, hi))
    seeds.append(np.clip(HOME_Q.astype(np.float64).reshape(6), lo, hi))

    p32 = p_tcp_target.astype(np.float32)
    tol_tcp_m = 0.055

    candidates: list[tuple[np.ndarray, float, float, bool, float, float, float, float]] = []
    # (q32, tcp_err, geom, obs_ok, obs_margin, sky_dot, carried_axis_align, elbow_over)
    try:
        from scipy.optimize import minimize as _sp_minimize
    except Exception:
        _sp_minimize = None

    def _refine_tip_pose(q_seed: np.ndarray) -> np.ndarray:
        """TCP 아래 gripper tip, tool-z, 웨더스트립 축(thong 방향)을 동시에 맞춘다."""
        if _sp_minimize is None or float(gripper_length_m) <= 1e-12:
            return np.asarray(q_seed, dtype=np.float64).reshape(6)
        q0 = np.clip(np.asarray(q_seed, dtype=np.float64).reshape(6), lo, hi)
        z_goal = tool_z.astype(np.float64).reshape(3)
        axis_goal = DEFAULT_CARRIED_AXIS_CENTER_FK.astype(np.float64).reshape(3)
        axis_idx = int(np.clip(int(carried_axis_index), 0, 2))
        axis_sign = float(carried_axis_sign)
        bounds = [(float(lo[i]), float(hi[i])) for i in range(6)]
        w_tip = 5000.0
        w_z = 12.0
        w_axis = 35.0
        w_elbow = 8.0
        w_reg = 0.003

        def _obj(qv: np.ndarray) -> float:
            qv = np.asarray(qv, dtype=np.float64).reshape(6)
            T = fk_full(qv)[0]
            task = _task_pos_from_T(
                T,
                gripper_length_m=gripper_length_m,
                gripper_axis_sign=gripper_axis_sign,
            )
            e = task - p_g1
            z = T[:3, 2].astype(np.float64)
            z = z / max(float(np.linalg.norm(z)), 1e-12)
            ang = float(np.arccos(np.clip(float(np.dot(z, z_goal)), -1.0, 1.0)))
            carried_axis = T[:3, axis_idx].astype(np.float64) * axis_sign
            carried_axis = carried_axis / max(float(np.linalg.norm(carried_axis)), 1e-12)
            # 막대는 ±방향이 같은 축이므로 dot^2로 평행성만 본다.
            axis_misalign = 1.0 - float(np.dot(carried_axis, axis_goal)) ** 2
            elbow_over = max(0.0, float(qv[2]) - DEFAULT_ELBOW_G_BRANCH_Q3_MAX_RAD)
            dq = qv - q0
            return (
                w_tip * float(np.dot(e, e))
                + w_z * ang * ang
                + w_axis * axis_misalign * axis_misalign
                + w_elbow * elbow_over * elbow_over
                + w_reg * float(np.dot(dq, dq))
            )

        res = _sp_minimize(
            _obj,
            q0,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 260, "ftol": 1e-11},
        )
        return np.clip(np.asarray(res.x, dtype=np.float64).reshape(6), lo, hi)

    for s in seeds:
        try:
            q_ik = solve_tcp_position_ik_dls(
                p32,
                np.asarray(s, dtype=np.float32),
                max_iters=420,
                pos_tol=2.5e-3,
            )
        except Exception:
            continue
        q64 = _refine_tip_pose(np.asarray(q_ik, dtype=np.float64).reshape(6))
        Terr = fk_full(q64)[0]
        task_pos = _task_pos_from_T(
            Terr,
            gripper_length_m=gripper_length_m,
            gripper_axis_sign=gripper_axis_sign,
        )
        err = float(np.linalg.norm(task_pos - p_g1))
        if err > tol_tcp_m:
            continue
        sky_dot = _tcp_tool_z_up_dot_fk(q64)
        if sky_dot > float(max_tool_z_up_dot):
            continue
        axis_idx = int(np.clip(int(carried_axis_index), 0, 2))
        carried_axis = Terr[:3, axis_idx].astype(np.float64) * float(carried_axis_sign)
        carried_axis = carried_axis / max(float(np.linalg.norm(carried_axis)), 1e-12)
        carried_axis_align = abs(float(np.dot(carried_axis, DEFAULT_CARRIED_AXIS_CENTER_FK)))
        if carried_axis_align < 0.90:
            continue
        elbow_over = max(0.0, float(q64[2]) - DEFAULT_ELBOW_G_BRANCH_Q3_MAX_RAD)
        obs_ok, obs_m = _demo7_q_start_obstacle_ok(
            q64,
            ext_clearance_m=ext_clearance_m,
            self_min_clearance_m=self_min_clearance_m,
            gripper_length_m=gripper_length_m,
            gripper_radius_m=gripper_radius_m,
            gripper_axis_sign=gripper_axis_sign,
            carried_length_m=carried_length_m,
            carried_radius_m=carried_radius_m,
            carried_sag_m=carried_sag_m,
            carried_axis_index=carried_axis_index,
            carried_axis_sign=carried_axis_sign,
        )
        _, joints, _, _ = fk_full(q64)
        shoulder_y = float(joints[1, 1])
        elbow_y = float(joints[2, 1])
        geom = elbow_y + 0.38 * shoulder_y
        candidates.append(
            (
                q64.astype(np.float32),
                err,
                geom,
                obs_ok,
                obs_m,
                sky_dot,
                carried_axis_align,
                elbow_over,
            )
        )

    if not candidates:
        log.warning(
            "demo7_place: G1 FK에 맞는 IK 후보 없음(또는 툴 하늘/충돌 필터) — 기록 관절만 사용."
        )
        return np.clip(q_rec.astype(np.float32), lo32, hi32)

    def _sort_key(c: tuple[np.ndarray, float, float, bool, float, float, float, float]) -> tuple:
        q_ik, err, geom, obs_ok, obs_m, sky_dot, carried_axis_align, elbow_over = c
        geom_term = geom + 14.0 * err
        if want_table2:
            # 무충돌 우선 → 여유 큰 것 → 테이블2 쪽 몸통(geom 작게)
            return (0 if obs_ok else 1, elbow_over, -carried_axis_align, -obs_m, geom_term, sky_dot)
        return (0 if obs_ok else 1, elbow_over, -carried_axis_align, -obs_m, -geom + 14.0 * err, sky_dot)

    candidates.sort(key=_sort_key)
    best_q = candidates[0][0]
    if not candidates[0][3]:
        log.warning(
            "demo7_place: G1 IK는 됐으나 외부/자기/WS 무충돌 후보 없음 — "
            "여유 %.1f mm 인 해 사용. 책상 STL·``scene_obstacles`` AABB·``q0_ext_clearance`` 확인.",
            max(candidates[0][4], -999.0) * 1000.0,
        )
    return np.clip(best_q, lo32, hi32)


# PLACE 그리퍼는 TCP 아래로 수직 장착: tool-z 목표축은 FK 기준 아래(-Z).
DEFAULT_TOOL_Z_CENTER_FK = np.array([0.0, 0.0, -1.0], dtype=np.float64)
# 웨더스트립은 ``carried_axis_index`` 축으로 잡고, 시작 시 thong의 긴 축과 평행해야 한다.
_thong_span = (THONG_MAX.astype(np.float64) - THONG_MIN.astype(np.float64)).reshape(3)
_thong_axis_i = int(np.argmax(np.abs(_thong_span[:2])))
DEFAULT_CARRIED_AXIS_CENTER_FK = np.eye(3, dtype=np.float64)[_thong_axis_i]
DEFAULT_ELBOW_G_BRANCH_Q3_MAX_RAD = -0.25


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).reshape(3)
    n = float(np.linalg.norm(v))
    return v / max(n, 1e-12)


def _rodrigues_rotate_vector(v: np.ndarray, k: np.ndarray, theta: float) -> np.ndarray:
    """v 를 단위축 k 주위로 theta [rad] 회전."""
    v = np.asarray(v, dtype=np.float64).reshape(3)
    k = _unit(k)
    ct, st = float(np.cos(theta)), float(np.sin(theta))
    return ct * v + st * np.cross(k, v) + (1.0 - ct) * float(np.dot(k, v)) * k


def _rotate_toward(from_v: np.ndarray, to_v: np.ndarray, max_delta_rad: float) -> np.ndarray:
    """from_v 를 to_v 쪽으로 최대 max_delta_rad 만큼 회전한 단위벡터."""
    a = _unit(from_v)
    b = _unit(to_v)
    axis = np.cross(a, b)
    na = float(np.linalg.norm(axis))
    if na < 1e-9:
        return a
    full = float(np.arccos(np.clip(float(np.dot(a, b)), -1.0, 1.0)))
    if full < 1e-9:
        return a
    step = min(max_delta_rad, full)
    return _unit(_rodrigues_rotate_vector(a, axis / na, step))


def clamp_rotation_tool_z_to_cone(
    R: np.ndarray,
    *,
    center: np.ndarray | None = None,
    max_angle_deg: float = 45.0,
) -> np.ndarray:
    """R(3×3) 의 TCP z축(R[:,2])이 center 와 이루는 각이 max_angle_deg 를 넘지 않게 보정.

    나머지 두 축은 z_new 에 직교하도록 Gram–Schmidt 로 재구성.
    """
    R = np.asarray(R, dtype=np.float64).copy()
    c = _unit(DEFAULT_TOOL_Z_CENTER_FK if center is None else center)
    z = _unit(R[:, 2])
    max_ang = np.radians(float(max_angle_deg))
    dot = float(np.clip(np.dot(z, c), -1.0, 1.0))
    ang = float(np.arccos(dot))
    if ang <= max_ang + 1e-9:
        return R.astype(np.float32)
    z = _rotate_toward(z, c, ang - max_ang)
    # 기존 TCP x축의 yaw를 최대한 보존한다. 고정 ref로 재구성하면
    # tool-z는 맞아도 웨더스트립 축(local Y)이 Y지그 방향에서 틀어진다.
    ref = R[:, 0].astype(np.float64)
    x = ref - float(np.dot(ref, z)) * z
    if float(np.linalg.norm(x)) < 1e-9:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(np.dot(ref, z))) > 0.92:
            ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        x = ref - float(np.dot(ref, z)) * z
    x = _unit(x)
    y = _unit(np.cross(z, x))
    x = _unit(np.cross(y, z))
    R_new = np.column_stack([x, y, z])
    return R_new.astype(np.float32)


def clamp_tool_z_forbid_sky_fk(
    R: np.ndarray,
    *,
    up_axis_fk: np.ndarray | None = None,
    max_up_dot: float = 0.0,
) -> np.ndarray:
    """TCP z(R[:,2])가 FK ``up_axis_fk``(기본 +Z, ‘하늘’) 반구로 dot이 ``max_up_dot`` 을 넘지 않게 보정.

    실공정에서 툴 접근축이 위를 보지 않도록 ``dot(z, up) <= max_up_dot`` (기본 0 = 수평 이하만).
    """
    R = np.asarray(R, dtype=np.float64).copy()
    up = _unit(
        np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if up_axis_fk is None
        else np.asarray(up_axis_fk, dtype=np.float64).reshape(3)
    )
    z = _unit(R[:, 2])
    md = float(max_up_dot)
    s = float(np.dot(z, up))
    if s <= md + 1e-10:
        return R.astype(np.float32)
    z_h = z - s * up
    nh = float(np.linalg.norm(z_h))
    if nh < 1e-9:
        h = _unit(np.cross(up, np.array([1.0, 0.0, 0.0], dtype=np.float64)))
        if float(np.linalg.norm(h)) < 1e-9:
            h = _unit(np.cross(up, np.array([0.0, 1.0, 0.0], dtype=np.float64)))
        z_new = h
    else:
        z_new = z_h / nh
    if abs(md) > 1e-12:
        z_new = _unit(z_new + md * up)
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(ref, z_new))) > 0.92:
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x = ref - float(np.dot(ref, z_new)) * z_new
    x = _unit(x)
    y = _unit(np.cross(z_new, x))
    x = _unit(np.cross(y, z_new))
    R_new = np.column_stack([x, y, z_new])
    return R_new.astype(np.float32)


# --- demo7_pick_and_place.py 와 동일 상수 (G1 thong / PLACE_APPROACH) ---
# 목표2: 시뮬 **테이블1** y_4×2 위에 웨더스트립이 올라가는 FK 위치.
#   Z는 TCP/그리퍼 끝이 아니라 웨더스트립 중심 높이:
#   max(y_4 상단) + weatherstrip 반경(25mm) + 끝단 처짐(20mm).
#   TCP는 여기에 gripper 길이만큼 더 위에 온다.
# 참고: 실기에서 찍은 관절각을 URDF ``fk_full``에 넣으면 y≈-516mm 등 **테이블2 쪽**이 나올 수 있음
# (실기 베이스/스테이지/축 부호 ≠ 시뮬 link0). 실기 플레이스 mm는 MoveL로 찍어 여기에 넣는 것이 안전.
PLACE_APPROACH_POINTS_MM_DEG_ROW0 = y4_pair_place_approach_mm_deg_from_sim_aabb()
PLACE_DOWN_Z_OFFSET_M = 0.110
PLACE_WEATHERSTRIP_RADIUS_M = 0.025
PLACE_WEATHERSTRIP_SAG_M = 0.020
# Y지그 위에 거의 얹히는 목표 여유. 2cm 처짐 후 양끝이 이 높이에 오도록 G2 중심을 잡는다.
PLACE_WEATHERSTRIP_SEAT_CLEARANCE_M = 0.002


def tcp_pose_mmdeg_to_xyz_and_R(pose_mm_deg: list | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """MoveL 포즈 → (tcp_xyz_m, R3x3). Euler 는 scipy fixed-axis 'xyz' [rad]."""
    p = np.asarray(pose_mm_deg, dtype=np.float64).reshape(6)
    xyz_m = p[:3] / 1000.0
    euler_rad = np.radians(p[3:6])
    rot = RSci.from_euler("xyz", euler_rad, degrees=False).as_matrix()
    return xyz_m.astype(np.float64), rot.astype(np.float64)


def rotation_from_tcp_tool_z(z_des: np.ndarray) -> np.ndarray:
    """단위 툴 접근축 ``z_des`` 를 ``R[:,2]`` 로 갖는 우핸드 직교 행렬 (x,y는 안정 ref)."""
    z = _unit(z_des)
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(ref, z))) > 0.92:
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x = ref - float(np.dot(ref, z)) * z
    x = _unit(x)
    y = _unit(np.cross(z, x))
    x = _unit(np.cross(y, z))
    return np.column_stack([x, y, z]).astype(np.float64)


def rotation_for_yjig_place() -> np.ndarray:
    """Y지그 플레이스 목표 자세.

    - TCP local Y축(웨더스트립 축, carried_axis_index=1)을 FK +X 방향으로 둔다.
    - TCP local Z축(그리퍼 축)은 FK -Z 방향으로 둬서 그리퍼가 아래를 향한다.

    그러면 웨더스트립 중심이 G2에 있을 때 양쪽 끝이 x=-/+ 방향 Y지그 위에 놓인다.
    """
    x_col = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    y_col = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    z_col = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    return np.column_stack([x_col, y_col, z_col]).astype(np.float64)


def place_down_mmdeg_from_approach_row(row_mm_deg: list | np.ndarray) -> np.ndarray:
    """초록 공 위치: y-jig 위에 놓인 웨더스트립 중심 FK 좌표."""
    r = np.array(row_mm_deg, dtype=np.float64).copy()
    y4_top_m = float(max(float(Y4_025_MAX[2]), float(Y4_075_MAX[2])))
    r[2] = (
        y4_top_m
        + PLACE_WEATHERSTRIP_RADIUS_M
        + PLACE_WEATHERSTRIP_SAG_M
        + PLACE_WEATHERSTRIP_SEAT_CLEARANCE_M
    ) * 1000.0
    return r


def build_demo7_place_tcp_goals(
    *,
    tool_z_cone_deg: float | None = None,
    tool_z_center_fk: np.ndarray | None = None,
    forbid_tool_z_sky: bool = True,
    tool_z_sky_up_axis_fk: np.ndarray | None = None,
    tool_z_max_sky_dot: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(goal1_xyz, goal2_xyz, goal1_R, goal2_R) FK 기준.

    tool_z_cone_deg 가 주어지면 목표 회전의 TCP z축을 원추로 제한.
    forbid_tool_z_sky 이면 TCP z 가 ``+up``(기본 FK +Z) 쪽으로 dot>max 를 못 하게 추가 클램프.
    """
    g1_xyz, _g1_R_moveL = tcp_pose_mmdeg_to_xyz_and_R(PLACE_G1_THONG_TCP_MM_DEG)
    # G1: 구(웨이포인트) **위치**는 유지, **자세는 아래·테이블 쪽 툴 z** (MoveL rxryrz는 무시)
    z_g1_face = _unit(
        DEFAULT_TOOL_Z_CENTER_FK
        if tool_z_center_fk is None
        else np.asarray(tool_z_center_fk, dtype=np.float64).reshape(3)
    )
    g1_R = rotation_from_tcp_tool_z(z_g1_face)
    down = place_down_mmdeg_from_approach_row(PLACE_APPROACH_POINTS_MM_DEG_ROW0)
    g2_xyz, _g2_R_moveL = tcp_pose_mmdeg_to_xyz_and_R(down)
    g2_R = rotation_for_yjig_place()
    if tool_z_cone_deg is not None and float(tool_z_cone_deg) > 0.0:
        g1_R = clamp_rotation_tool_z_to_cone(
            g1_R, center=tool_z_center_fk, max_angle_deg=float(tool_z_cone_deg)
        )
        g2_R = clamp_rotation_tool_z_to_cone(
            g2_R, center=tool_z_center_fk, max_angle_deg=float(tool_z_cone_deg)
        )
    if forbid_tool_z_sky:
        g1_R = clamp_tool_z_forbid_sky_fk(
            g1_R, up_axis_fk=tool_z_sky_up_axis_fk, max_up_dot=float(tool_z_max_sky_dot)
        )
        g2_R = clamp_tool_z_forbid_sky_fk(
            g2_R, up_axis_fk=tool_z_sky_up_axis_fk, max_up_dot=float(tool_z_max_sky_dot)
        )
    return (
        g1_xyz.astype(np.float32),
        g2_xyz.astype(np.float32),
        g1_R.astype(np.float32),
        g2_R.astype(np.float32),
    )
