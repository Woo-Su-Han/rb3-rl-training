"""
robot_fk_rb3.py — rb3_730es_u 6-DOF 정기구학 및 셀프 충돌 유틸리티

================================================================================
[FK 체인] joint.yaml (rb3_730es_u) 기반
================================================================================
  base    : Tz(0.1453) @ Rz(q1)         [link0 → link1, axis z]
  shoulder: Ry(q2)                       [link1 → link2, axis y, origin 0]
  elbow   : T(0,-0.00645,0.286) @ Ry(q3) [link2 → link3, axis y]
  wrist1  : Rz(q4)                       [link3 → link4, axis z, origin 0]
  wrist2  : Tz(0.344) @ Ry(q5)          [link4 → link5, axis y]
  wrist3  : Rz(q6)                       [link5 → link6, axis z, origin 0]

[폴리라인 뼈대] (4 꼭짓점, 3 구간)
  V0=[0,0,0] → V1=[0,0,0.1453] → V2=elbow → V3=TCP
  링크 기반 7점: 이산화 n_points=7, neighbor_exclusion=1 (논문 방식).
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

# rb3_730es_u URDF(xacro)는 joint.yaml의 limit를 그대로 씀 (rbpodo_description/robots/rb3_730es_u/joint.yaml).
_JOINT_ORDER = ("base", "shoulder", "elbow", "wrist1", "wrist2", "wrist3")
# joint.yaml에 max_acceleration이 없음 → 환경에서 쓰던 discrete smooth 비율을 Δq 스텝 상한에 그대로 사용.
DEFAULT_DDQ_TO_DQ_STEP_RATIO = 6.0 / 5.0


def _rb3_joint_yaml_path() -> Path:
    # .../src/rbpodo_rl/rbpodo_rl/envs/robot_fk_rb3.py → repo 루트의 sibling `rbpodo_ros2` 찾기
    src_dir = Path(__file__).resolve().parents[3]
    return src_dir / "rbpodo_ros2" / "rbpodo_description" / "robots" / "rb3_730es_u" / "joint.yaml"


def _load_rb3_joint_limits_and_velocity() -> tuple[np.ndarray, np.ndarray]:
    """joint.yaml에서 (JOINT_LIMITS (6,2), max velocity (6,) [rad/s]). 실패 시 보수적 폴백."""
    fallback_lim = np.array([[-np.pi, np.pi]] * 6, dtype=np.float32)
    fallback_vel = np.full(6, 3.14, dtype=np.float32)
    path = _rb3_joint_yaml_path()
    if not path.is_file():
        return fallback_lim.copy(), fallback_vel.copy()
    text = path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore[import-untyped]

        data = yaml.safe_load(text)
        lim = np.zeros((6, 2), dtype=np.float32)
        vel = np.zeros(6, dtype=np.float32)
        for i, name in enumerate(_JOINT_ORDER):
            block = data[name]
            lo = float(block["limit"]["lower"])
            hi = float(block["limit"]["upper"])
            v = float(block["limit"]["velocity"])
            lim[i, 0], lim[i, 1] = lo, hi
            vel[i] = v
        return lim, vel
    except Exception:
        pass
    lowers = [float(x) for x in re.findall(r"(?m)^\s+lower:\s*([-\d.eE+]+)\s*$", text)]
    uppers = [float(x) for x in re.findall(r"(?m)^\s+upper:\s*([-\d.eE+]+)\s*$", text)]
    vels = [float(x) for x in re.findall(r"(?m)^\s+velocity:\s*([-\d.eE+]+)\s*$", text)]
    if len(lowers) != 6 or len(uppers) != 6 or len(vels) != 6:
        return fallback_lim.copy(), fallback_vel.copy()
    lim = np.stack([np.array(lowers, dtype=np.float32), np.array(uppers, dtype=np.float32)], axis=1)
    return lim, np.array(vels, dtype=np.float32)


JOINT_LIMITS, JOINT_VELOCITY_MAX_RAD_S = _load_rb3_joint_limits_and_velocity()


def rb3_dq_step_caps_from_urdf(step_sleep: float) -> tuple[float, float]:
    """URDF joint limit velocity [rad/s] × 스텝 시간 → 어깨군/손목군별 한 스텝 최대 |Δq| [rad]."""
    dt = float(step_sleep)
    v = JOINT_VELOCITY_MAX_RAD_S
    return float(np.min(v[:3]) * dt), float(np.min(v[3:]) * dt)


def rb3_resolve_step_dq_ddq(
    step_sleep: float,
    dq_max_pos: float | None,
    dq_max_ori: float | None,
    ddq_max_pos: float | None,
    ddq_max_ori: float | None,
) -> tuple[float, float, float, float]:
    """None 이면 URDF 속도 기반 스텝 상한; ddq None 이면 DEFAULT_DDQ_TO_DQ_STEP_RATIO × 확정된 dq."""
    cap_pos, cap_ori = rb3_dq_step_caps_from_urdf(step_sleep)
    if dq_max_pos is None:
        dq_max_pos = cap_pos
    if dq_max_ori is None:
        dq_max_ori = cap_ori
    if ddq_max_pos is None:
        ddq_max_pos = DEFAULT_DDQ_TO_DQ_STEP_RATIO * float(dq_max_pos)
    if ddq_max_ori is None:
        ddq_max_ori = DEFAULT_DDQ_TO_DQ_STEP_RATIO * float(dq_max_ori)
    return float(dq_max_pos), float(dq_max_ori), float(ddq_max_pos), float(ddq_max_ori)

# ── 기본 변환 행렬 ──────────────────────────────────────────────────

def _Rz(t: float) -> np.ndarray:
    c, s = np.cos(t), np.sin(t)
    return np.array(
        [[c, -s, 0, 0],
         [s,  c, 0, 0],
         [0,  0, 1, 0],
         [0,  0, 0, 1]], dtype=float
    )


def _Ry(t: float) -> np.ndarray:
    c, s = np.cos(t), np.sin(t)
    return np.array(
        [[ c, 0, s, 0],
         [ 0, 1, 0, 0],
         [-s, 0, c, 0],
         [ 0, 0, 0, 1]], dtype=float
    )


def _T(x: float, y: float, z: float) -> np.ndarray:
    return np.array(
        [[1, 0, 0, x],
         [0, 1, 0, y],
         [0, 0, 1, z],
         [0, 0, 0, 1]], dtype=float
    )


# ── 정기구학(FK) ────────────────────────────────────────────────────

def fk_full(q: np.ndarray) -> tuple:
    """
    rb3_730es_u 6-DOF 정기구학.

    URDF 체인 (rb3_730es_u.urdf):
        link0 → [base joint  Tz(0.1453) Rz(q1)] → link1
        link1 → [shoulder    Ry(q2)             ] → link2
        link2 → [elbow       T(0,-0.00645,0.286) Ry(q3)] → link3
        link3 → [wrist1      Rz(q4)             ] → link4
        link4 → [wrist2      Tz(0.344) Ry(q5)   ] → link5
        link5 → [wrist3      Rz(q6)             ] → link6
        link6 → [tcp_joint   Tz(0.1)  fixed     ] → tcp

    Args
        q: (6,) 관절 각도 [rad]

    Returns
        T07        : (4,4) 월드→TCP 변환 행렬 (tcp_joint 0.1m 포함)
        joints     : (5,3) 관절 위치 [P_base, P_shoulder, P_elbow, P_wrist2, P_tcp]
        pts_tran   : (4,3) 폴리라인 꼭짓점 (이산화·시각화용)
        polyline_pts: pts_tran 과 동일
    """
    q = np.asarray(q, dtype=float).flatten()
    q1, q2, q3, q4, q5, q6 = q

    T = np.eye(4, dtype=float)
    P0 = T[:3, 3].copy()                   # [0, 0, 0]  world origin

    # base: Tz(0.1453) @ Rz(q1)
    T = T @ _T(0, 0, 0.1453) @ _Rz(q1)
    P1 = T[:3, 3].copy()                   # shoulder joint

    # shoulder: Ry(q2)
    T = T @ _Ry(q2)

    # elbow: T(0, -0.00645, 0.286) @ Ry(q3)
    T = T @ _T(0, -0.00645, 0.286) @ _Ry(q3)
    P2 = T[:3, 3].copy()                   # elbow / wrist1

    # wrist1: Rz(q4)
    T = T @ _Rz(q4)

    # wrist2: Tz(0.344) @ Ry(q5)
    T = T @ _T(0, 0, 0.344) @ _Ry(q5)
    P3 = T[:3, 3].copy()                   # wrist2

    # wrist3: Rz(q6)
    T = T @ _Rz(q6)

    # tcp_joint: Tz(0.1) fixed  ← URDF: <origin xyz="0 0 0.1"/>
    T = T @ _T(0, 0, 0.1)
    P4 = T[:3, 3].copy()                   # 실제 TCP (wrist2에서 0.1m 오프셋 포함)

    T07          = T.astype(np.float32)
    joints       = np.array([P0, P1, P2, P3, P4], dtype=np.float32)
    polyline_pts = np.array([P0, P1, P2, P3, P4], dtype=np.float32)  # TCP 포함 5꼭짓점
    pts_tran     = polyline_pts.copy()

    return T07, joints, pts_tran, polyline_pts


# ── TCP Jacobian / 조작도 (특이점 회피용) ───────────────────────────

def tcp_linear_jacobian_numeric(
    q: np.ndarray,
    eps: float = 1e-5,
    p_tcp: np.ndarray | None = None,
) -> np.ndarray:
    """TCP 위치(3)에 대한 수치 Jacobian ∂p_tcp/∂q → (3, 6) [m/rad].

    p_tcp: 이미 계산된 TCP 위치 (3,)이면 fk_full(q) 1회 생략.
    """
    q = np.asarray(q, dtype=float).flatten()
    if q.shape[0] != 6:
        raise ValueError("q must be (6,)")
    if p_tcp is None:
        p0 = fk_full(q)[0][:3, 3].astype(np.float64)
    else:
        p0 = np.asarray(p_tcp, dtype=np.float64).reshape(3)
    J = np.zeros((3, 6), dtype=np.float64)
    for i in range(6):
        dq = np.zeros(6, dtype=np.float64)
        dq[i] = eps
        p1 = fk_full(q + dq)[0][:3, 3].astype(np.float64)
        J[:, i] = (p1 - p0) / eps
    return J


def tcp_manipulability_mu(
    q: np.ndarray,
    eps: float = 1e-5,
    p_tcp: np.ndarray | None = None,
) -> float:
    """Yoshikawa 조작도(위치만): μ = sqrt(det(J J^T)).

    J는 (3,6). μ가 작을수록 특이점 근처(팔 완전 펼침, 손목 특이 등).
    """
    J = tcp_linear_jacobian_numeric(q, eps=eps, p_tcp=p_tcp)
    det_g = float(np.linalg.det(J @ J.T))
    if det_g <= 0.0:
        return 0.0
    return float(np.sqrt(det_g))


def solve_tcp_position_ik_dls(
    target_p: np.ndarray,
    q_seed: np.ndarray,
    *,
    max_iters: int = 150,
    pos_tol: float = 4e-3,
    damping: float = 8e-3,
    step_scale: float = 0.9,
    eps_jac: float = 1e-5,
) -> np.ndarray:
    """TCP 위치만 맞추는 damped least-squares IK. 자세는 시드에서 자연스럽게 따라감.

    관절 한계는 매 스텝 클립. PLACE 에서 빨간 구(G1) 위치로 에피소드 시작할 때 사용.
    """
    q = np.asarray(q_seed, dtype=np.float64).reshape(6).copy()
    p_tgt = np.asarray(target_p, dtype=np.float64).reshape(3)
    lo = JOINT_LIMITS[:, 0].astype(np.float64)
    hi = JOINT_LIMITS[:, 1].astype(np.float64)
    lam2 = float(damping) ** 2
    for _ in range(int(max_iters)):
        T07 = fk_full(q)[0]
        p = np.asarray(T07[:3, 3], dtype=np.float64).reshape(3)
        e = p_tgt - p
        if float(np.linalg.norm(e)) <= float(pos_tol):
            break
        J = tcp_linear_jacobian_numeric(q, eps=float(eps_jac), p_tcp=p)
        JJt = J @ J.T
        dq = J.T @ np.linalg.solve(JJt + lam2 * np.eye(3), e)
        q = np.clip(q + float(step_scale) * dq, lo, hi)
    return q.astype(np.float32)


# ── 이산화 ─────────────────────────────────────────────────────────

def _discretize_polyline(poly_pts: np.ndarray, n_points: int = 100) -> np.ndarray:
    """
    폴리라인 꼭짓점 → 호길이 균등 n_points 개 점.
    """
    P = np.asarray(poly_pts, dtype=float)
    if P.ndim != 2 or P.shape[0] < 2 or P.shape[1] != 3:
        raise ValueError("poly_pts must be (M,3) with M>=2")

    # 연속 중복 제거
    keep = [0]
    for i in range(1, len(P)):
        if np.linalg.norm(P[i] - P[keep[-1]]) > 1e-12:
            keep.append(i)
    P = P[keep]
    if len(P) < 2:
        return np.repeat(P[:1], n_points, axis=0)

    seg_len = np.linalg.norm(P[1:] - P[:-1], axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    total = cum[-1]
    if total <= 1e-12:
        return np.repeat(P[:1], n_points, axis=0)

    s_targets = np.linspace(0.0, total, n_points)
    out = np.zeros((n_points, 3), dtype=float)
    j = 0
    for i, s in enumerate(s_targets):
        while j < len(seg_len) - 1 and s > cum[j + 1]:
            j += 1
        s0, s1 = cum[j], cum[j + 1]
        t = 0.0 if (s1 - s0) <= 1e-12 else (s - s0) / (s1 - s0)
        out[i] = P[j] + t * (P[j + 1] - P[j])
    return out


def discretize_from_fk_output(
    polyline_pts: np.ndarray,
    joints: np.ndarray,
    n_points: int = 100,
) -> np.ndarray:
    """
    FK 출력으로 폴리라인을 n_points 개로 이산화.
    양 끝은 joints[0](베이스)와 joints[-1](TCP)로 보정.
    """
    disc = _discretize_polyline(polyline_pts, n_points=n_points)
    disc[0]  = joints[0]
    disc[-1] = joints[-1]
    return disc.astype(np.float32)


# ── 거리 계산 ───────────────────────────────────────────────────────

def pairwise_distance_matrix(pts: np.ndarray) -> np.ndarray:
    """(N,3) → (N,N) 유클리드 거리 행렬."""
    diff = pts[:, None, :] - pts[None, :, :]   # (N,N,3)
    return np.sqrt(np.sum(diff ** 2, axis=-1)).astype(np.float32)


# ── URDF 기반 구(sphere) 충돌 모델 ─────────────────────────────
#
# rb3_730es_u.urdf 관성 Izz에서 반경 추정 (r ≈ √(2·Izz/m)):
#   link2 (upper arm, m=4.227 Izz=0.005):    r ≈ 0.049 m
#   link3 (elbow,     m=1.45  Izz=0.001):    r ≈ 0.037 m
#   link4 (forearm,   m=1.798 Izz=0.003):    r ≈ 0.058 m  (광폭 전완)
#   link5 (wrist,     m=0.944 Izz=0.000515): r ≈ 0.033 m
#   link6 (flange,    m=0.05  Izz=0.0000352):r ≈ 0.038 m
#
# 7 대표점: [P0_base, P1_shoulder, Pmid12_upperarm,
#             P2_elbow, Pmid23_forearm, P3_wrist2, P4_tcp]
#   - tcp_joint 0.1m 오프셋이 반영된 진짜 TCP 위치 (fk_full 수정 후)
#   - 비인접(|i-j| >= 2) 쌍만 충돌 검사 → 15 쌍

LINK_RADII = np.array(
    [0.07,   # P0: 고정 베이스 기둥 (보수적으로 넓게)
     0.05,   # P1: shoulder joint (link1/link2 연결부) ≈ link2 radius
     0.05,   # Pmid12: 상완 중간점
     0.04,   # P2: elbow joint (link2/link3) ≈ link3 radius
     0.06,   # Pmid23: 전완 중간점 (link4 광폭 구간)
     0.033,  # P3: wrist2 joint (link4/link5) ≈ link5 radius
     0.038,  # P4: TCP / wrist3 (link6 플랜지)
    ], dtype=np.float32,
)

# backward compat alias
LINK_NEIGHBOR_EXCLUSION = 1


def link_collision_points(joints: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    FK joints(5,3) → 7 대표점 + per-link 반경.

    대표점 구성:
        [P0, P1, Pmid12, P2, Pmid23, P3, P4]
        - Pmid12 = midpoint(P1, P2) : 상완 중간
        - Pmid23 = midpoint(P2, P3) : 전완 중간

    Returns
        pts   : (7,3) float32
        radii : (7,) float32  ← LINK_RADII
    """
    P0, P1, P2, P3, P4 = joints
    Pmid12 = ((P1 + P2) * 0.5).astype(np.float32)
    Pmid23 = ((P2 + P3) * 0.5).astype(np.float32)
    pts = np.array([P0, P1, Pmid12, P2, Pmid23, P3, P4], dtype=np.float32)
    return pts, LINK_RADII.copy()


def link_surface_distance_matrix(pts: np.ndarray, radii: np.ndarray) -> np.ndarray:
    """
    캡슐 모델 표면 거리 행렬.

    d_surface(i,j) = d_center(i,j) - r_i - r_j

    인접 쌍(|i-j| <= 1)은 nan (같은 링크 또는 직결 링크).
    d_surface <= 0 이면 캡슐 겹침 = 자기충돌.

    Returns
        D_surf : (7,7) float32  (대각·인접 = nan)
    """
    D_center = pairwise_distance_matrix(pts)
    D_surf   = D_center - radii[:, None] - radii[None, :]
    n = len(pts)
    for i in range(n):
        for j in range(max(0, i - 1), min(n, i + 2)):
            D_surf[i, j] = np.nan
    return D_surf.astype(np.float32)


def topk_surface_distances(
    D_surf: np.ndarray,
    k: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """
    표면 거리 행렬 상삼각(i < j, |i-j|>=2) 중 최소 k 쌍 추출.

    Returns
        topk_d    : (k,) 표면 거리 [m]
        topk_norm : (k,) 쌍 인덱스 정규화  (i*n+j) / (n²-1)
    """
    n    = D_surf.shape[0]
    norm = float(n * n - 1) or 1.0
    pairs: list[tuple[float, int]] = []
    for i in range(n):
        for j in range(i + 2, n):
            v = D_surf[i, j]
            if not np.isnan(v):
                pairs.append((float(v), i * n + j))
    pairs.sort()

    if not pairs:
        return np.full(k, 999.0, np.float32), np.zeros(k, np.float32)

    while len(pairs) < k:
        pairs.append(pairs[-1])

    topk_d    = np.array([p[0] for p in pairs[:k]], dtype=np.float32)
    topk_norm = np.array([p[1] / norm for p in pairs[:k]], dtype=np.float32)
    return topk_d, topk_norm


def nearest_nonlocal_distance(
    D: np.ndarray,
    neighbor_exclusion: int = 1,
) -> np.ndarray:
    """
    (N,N) 거리 행렬 → 각 점 i의 비인접(|i-j|>exclusion) 최소 거리.
    반환: dmin (N,)  NaN 포함 가능.
    """
    D = np.asarray(D, dtype=float)
    n = D.shape[0]
    dmin = np.full(n, np.nan, dtype=float)
    idx = np.arange(n)
    for i in range(n):
        valid = np.abs(idx - i) > neighbor_exclusion
        if np.any(valid):
            dmin[i] = np.min(D[i, valid])
    return dmin.astype(np.float32)


def topk_dmin_with_indices(
    dmin: np.ndarray,
    k: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    dmin (N,) 에서 가장 작은 k 개 항목 추출.

    Returns
        topk_d        : (k,) 거리
        topk_idx      : (k,) 원본 인덱스
        topk_idx_norm : (k,) 정규화 인덱스 (0~1)
    """
    dmin = np.asarray(dmin, dtype=float)
    n = len(dmin)
    valid_mask = ~np.isnan(dmin)
    valid_idx  = np.where(valid_mask)[0]

    if len(valid_idx) == 0:
        pad_d   = np.ones(k, dtype=np.float32) * 999.0
        pad_idx = np.zeros(k, dtype=np.int32)
        return pad_d, pad_idx, np.zeros(k, dtype=np.float32)

    sorted_i   = np.argsort(dmin[valid_idx])
    picked_idx = valid_idx[sorted_i[:k]]

    if len(picked_idx) < k:
        last = picked_idx[-1] if len(picked_idx) > 0 else 0
        picked_idx = np.concatenate(
            [picked_idx, np.full(k - len(picked_idx), last, dtype=np.int32)]
        )

    topk_d        = dmin[picked_idx].astype(np.float32)
    topk_idx      = picked_idx.astype(np.int32)
    topk_idx_norm = (picked_idx.astype(np.float32) / max(n - 1, 1)).astype(np.float32)
    return topk_d, topk_idx, topk_idx_norm


# ── 자세 오차 ──────────────────────────────────────────────────────

def orientation_error_rotvec(
    R_end: np.ndarray,
    R_goal: np.ndarray,
) -> tuple[np.ndarray, float]:
    """
    두 회전 행렬의 오차를 회전벡터(axis-angle)로 반환.

    R_err = R_goal^T @ R_end  →  rotvec = axis * angle

    Returns
        e_ori    : (3,) 회전 오차 벡터 [rad]
        ori_err  : float 오차 크기 [rad]
    """
    R_err = np.asarray(R_goal, dtype=float).T @ np.asarray(R_end, dtype=float)
    cos_t = np.clip((np.trace(R_err) - 1.0) / 2.0, -1.0, 1.0)
    angle = float(np.arccos(cos_t))

    if angle < 1e-8:
        return np.zeros(3, dtype=np.float32), 0.0

    sin_t = np.sin(angle)
    axis = np.array(
        [R_err[2, 1] - R_err[1, 2],
         R_err[0, 2] - R_err[2, 0],
         R_err[1, 0] - R_err[0, 1]],
        dtype=float,
    ) / (2.0 * sin_t)

    return (axis * angle).astype(np.float32), angle


# ── 시각화 ─────────────────────────────────────────────────────────

def fk_and_visualize(
    q: list | np.ndarray,
    show: bool = True,
) -> tuple:
    """
    q에 대한 FK 수행 + matplotlib 3D 시각화.

    Returns
        T07, joints, pts_tran, polyline_pts  (fk_full 과 동일)
    """
    T07, joints, pts_tran, polyline_pts = fk_full(q)

    if show:
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=(7, 7))
        ax  = fig.add_subplot(111, projection="3d")

        # 링크(뼈대) 선
        for i in range(len(pts_tran) - 1):
            p0, p1 = pts_tran[i], pts_tran[i + 1]
            ax.plot(
                [p0[0], p1[0]], [p0[1], p1[1]], [p0[2], p1[2]],
                color="k", linewidth=3,
            )

        # 관절 점
        ax.scatter(joints[:, 0], joints[:, 1], joints[:, 2], color="r", s=80)
        for i, p in enumerate(joints):
            ax.text(p[0], p[1], p[2], f"P{i}", fontsize=9)

        ax.set_title("rb3_730es_u FK – links=black, joints=red")
        ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
        ax.set_xlim(-0.7, 0.7); ax.set_ylim(-0.7, 0.7); ax.set_zlim(0, 0.9)
        ax.view_init(elev=25, azim=45)
        plt.tight_layout()
        plt.show()

    return T07, joints, pts_tran, polyline_pts


# ── 단독 실행 확인 ─────────────────────────────────────────────────

if __name__ == "__main__":
    import time

    q_test = [0.5, -0.3, 0.8, 0.2, -0.5, 1.0]
    t0 = time.time()

    T07, joints, pts_tran, polyline_pts = fk_full(q_test)
    pts, radii   = link_collision_points(joints)
    D_surf       = link_surface_distance_matrix(pts, radii)
    topk_d, topk_norm = topk_surface_distances(D_surf, k=5)
    d_eff        = float(np.nanmin(D_surf))

    R_end  = T07[:3, :3]
    R_goal = np.eye(3, dtype=np.float32)
    e_ori, ori_err = orientation_error_rotvec(R_end, R_goal)

    print(f"Elapsed  : {(time.time()-t0)*1000:.1f} ms")
    print(f"TCP pos  : {T07[:3,3].round(4)}  (tcp_joint 0.1m 포함)")
    print(f"TCP ori  : {ori_err:.4f} rad")
    print(f"d_eff    : {d_eff:.4f} m  (캡슐 표면 최소거리)")
    print(f"topk_d   : {topk_d.round(4)}")
    print(f"e_ori    : {e_ori.round(4)}")

    fk_and_visualize(q_test, show=True)
