"""
scene_obstacles.py — 환경 내 정적 장애물 기하학 (FK 좌표계 기준)

RB3-730ES 설명서 반영 상수: RB3_730ES_MAX_REACH_M, RB3_730ES_AREA_A_*,
tcp_in_manual_singular_zone_xy, rb3_730es_max_payload_kg, singular_zone_tcp_reward.

================================================================================
좌표 변환 메모
================================================================================
  FK 좌표계  = Robot 1 link0 원점 기준 (정역학/보상/장애물 전부 FK)
  world 좌표 = FK 좌표 + ROBOT1_WORLD

  ROBOT1_WORLD 는 URDF 의 rb3_1_world_joint 원점과 일치해야 함.
  XY 스테이지 기준 robot1 link0 world (stage_x=-0.3, stage_y=0.0, y_joint_init=-0.15 반영):
      x = stage_x(-0.3) + mount_x(+0.202) = -0.098
      y = y_joint_init(-0.15) + 0 = -0.15
      z = 0(ground) + 0.155(table_y) + 0.140(top_joint) + 0.002(robot1_z) = 0.297

  Gazebo world 파일에서 얻은 테이블 pose 를 FK 기준으로 변환:
    roll=π/2 변환: world_x = local_x,  world_y = -local_z + pose_y,  world_z = local_y
    FK_x = world_x + 0.098,  FK_y = world_y + 0.15,  FK_z = world_z − 0.297

  테이블 1 STL mm 크기: x=[0,2000], y=[0,400], z=[0,400] → scale 0.001 → m
    pose_x=-1.0, pose_y=0.805 → world x=[-1.0,1.0], y=[0.405,0.805], z=[0,0.4]
    FK    x=[-0.902,1.098], y=[0.555,0.955], z=[-0.297,0.103]

  테이블 2 STL mm 크기: x=[0,1900], y=[0,400], z=[0,470] → scale 0.001 → m
    pose_x=-0.95, pose_y=-0.405 → world x=[-0.95,0.95], y=[-0.875,-0.405], z=[0,0.4]
    FK    x=[-0.852,1.048], y=[-0.725,-0.255], z=[-0.297,0.103]

  XY 선형 스테이지 (table_y: base 652×155×670mm, table_x: top 646×225×300mm):
    stage_x=-0.3, stage_y=0.0, y_joint_init=-0.15
    x-stage(table_y): world x=[-0.626,0.026], y=[-0.335,0.335], z=[0,0.155]
      FK x=[-0.528,0.124], y=[-0.185,0.485], z=[-0.297,-0.142]
    y-stage(table_x): world x=[-0.623,0.023], y=[-0.300,0.000], z=[0.155,0.380]
      FK x=[-0.525,0.121], y=[-0.150,0.150], z=[-0.142,0.083]

  Robot 2 link0 world (XY 스테이지 기준):
      x = stage_x(-0.3) + mount_x(-0.248) = -0.548,  y=-0.15,  z≈0.295
    → FK: (-0.450, 0.0, ~-0.002)  ← robot1과 상대 위치 불변
    보수적 박스 (home pose 기준, 전방향 여유 포함):
    FK    x=[-0.600,-0.300], y=[-0.15,0.15], z=[-0.05,0.95]
"""

from __future__ import annotations
import numpy as np

# ── Robot 1 link0 원점의 Gazebo world 위치 (마커 시각화 전용) ───────────
# 실제값: stage_x(-0.3)+mount_x(0.202)=-0.098, y=-0.15, z=0.155+0.140+0.002=0.297
ROBOT1_WORLD = np.array([-0.098, -0.15, 0.297], dtype=np.float64)

# ── AABB 장애물 (FK 좌표계 = world − ROBOT1_WORLD, float32) ──────────
#   FK_x = world_x + 0.098,  FK_y = world_y + 0.15,  FK_z = world_z − 0.297

# 테이블 1 (로봇 +Y 쪽): world x=[-1.0,1.0], y=[0.405,0.805], z=[0,0.4]
TABLE1_MIN = np.array([-0.902,  0.555, -0.297], dtype=np.float32)
TABLE1_MAX = np.array([ 1.098,  0.955,  0.103], dtype=np.float32)
TABLE1_TOP_Z: float = 0.103   # FK z 기준 테이블 상면 높이

# 테이블 2 (로봇 -Y 쪽): world x=[-0.95,0.95], y=[-0.875,-0.405], z=[0,0.4]
TABLE2_MIN = np.array([-0.852, -0.725, -0.297], dtype=np.float32)
TABLE2_MAX = np.array([ 1.048, -0.255,  0.103], dtype=np.float32)
TABLE2_TOP_Z: float = 0.103

# ── 테이블 위 소물 FK AABB (rb3_rl.world pose·STL bounds와 동기) ─────────
# y_4.STL mm: x[0,100], y[0,259.3371], z[0.1260787,141.9351] → scale 0.001
#   pose roll=π/2: world=(lx+Tx, -lz+Ty, ly+Tz), 테이블1과 동일
#   Ty=0.547: TABLE1 로봇 쪽 edge(world y=0.405)에 더 가깝게 배치.
#   X는 TABLE1 중심(world x=0, FK x=0.098)에 슬롯 중심이 오도록 중앙 정렬.
#   y_4_x025: (-0.300, 0.547, 0.4), y_4_x075: (0.200, 0.547, 0.4)
# thong: roll=π/2 yaw=π → world=(-lx+Tx, lz+Ty, ly+Tz), pose (0.45,-0.594,0.4)
#   thong STL mm: x[0,906], y[0,100], z[0,131]
Y4_025_MIN = np.array([-0.202, 0.555, 0.103], dtype=np.float32)
Y4_025_MAX = np.array([-0.102, 0.697, 0.362], dtype=np.float32)
Y4_075_MIN = np.array([ 0.298, 0.555, 0.103], dtype=np.float32)
Y4_075_MAX = np.array([ 0.398, 0.697, 0.362], dtype=np.float32)
THONG_MIN = np.array([-0.358, -0.444, 0.103], dtype=np.float32)
THONG_MAX = np.array([0.548, -0.302, 0.203], dtype=np.float32)


def thong_place_waypoint_mm_deg_temp(
    rx_deg: float = -110.0,
    ry_deg: float = 0.0,
    rz_deg: float = 89.96,
    *,
    z_clearance_above_top_m: float = 0.10,
) -> list[float]:
    """임시 MoveL 목표1: thong 위 공중 TCP [mm, deg].

    XY 는 FK AABB 수평 기하중심, **Z 는 thong 상면(THONG_MAX z) + z_clearance_above_top_m**
    (박스 안심이 아니라 thong **위**에서 시작/마커용).
    """
    cxy = (THONG_MIN.astype(np.float64) + THONG_MAX.astype(np.float64)) * 0.5
    z_tcp = float(THONG_MAX[2]) + float(z_clearance_above_top_m)
    return [
        float(cxy[0] * 1000.0),
        float(cxy[1] * 1000.0),
        float(z_tcp * 1000.0),
        float(rx_deg),
        float(ry_deg),
        float(rz_deg),
    ]


def y4_pair_place_approach_mm_deg_from_sim_aabb(
    rx_deg: float = -87.21,
    ry_deg: float = 2.97,
    rz_deg: float = -179.83,
    approach_z_mm: float = 470.0,
) -> list[float]:
    """테이블1 위 y_4×2 사이 FK 슬롯 중심 MoveL [mm, deg].

    X: 왼쪽 y_4 의 +x 면과 오른쪽 y_4 의 −x 면 사이 중점. Y: 두 박스 공통 y 구간 중심.
    위 ``Y4_*`` 박스는 ``rb3_rl.world`` 와 동기.

    예전 데모 상수 ``y≈-745 mm`` 는 이 레포 FK 기준으로 **테이블2(−y) 쪽**이라
    thong(목표1)과 같은 편으로 보이며, 시뮬 테이블1 플레이스와는 맞지 않음.
    실기 셀 좌표는 MoveL로 다시 찍어 이 함수 기본값을 교체하면 됨.
    """
    cx_m = float(Y4_025_MAX[0] + Y4_075_MIN[0]) * 0.5
    cy_m = float(Y4_025_MIN[1] + Y4_025_MAX[1]) * 0.5
    return [
        cx_m * 1000.0,
        cy_m * 1000.0,
        float(approach_z_mm),
        float(rx_deg),
        float(ry_deg),
        float(rz_deg),
    ]


# 로봇 2 (홈포지션 q=0 실제 크기 기반)
# Robot2 link0 world (-0.548, 0.0, ~0.295) → FK1 (-0.450, 0, ~-0.002)
# robot1과 robot2의 상대 위치 불변: FK_x=-0.450, FK_y=0.0
# 링크 최대반경 0.07m + 여유 0.05m 포함
# x: -0.450 ± (0.07+0.05) = [-0.520, -0.380] → 여유 더해 [-0.550, -0.340]
# y:  0.000 ± (0.07+0.05) = [-0.120, 0.120]
# z: ~-0.002 - 0.08 = -0.082 → -0.086,  0.875 + 0.07 = 0.945
ROBOT2_MIN = np.array([-0.550, -0.120, -0.086], dtype=np.float32)
ROBOT2_MAX = np.array([-0.340,  0.120,  0.945], dtype=np.float32)

# XY 선형 스테이지 받침대 (stage_x=-0.3, stage_y=0.0, y_joint_init=-0.15)
# x-stage(lower): FK x=[-0.528,0.124], y=[-0.185,0.485], z=[-0.297,-0.142]
# y-stage(upper): FK x=[-0.525,0.121], y=[-0.150,0.150], z=[-0.142, 0.083]
# ※ compute_ext_obstacle_dists 에서 미사용 (문서 전용)
PEDESTAL_MIN = np.array([-0.528, -0.185, -0.297], dtype=np.float32)
PEDESTAL_MAX = np.array([ 0.124,  0.485,  0.083], dtype=np.float32)

# 바닥 (world z=0 → FK z=−0.297), 이 임계값 이하면 바닥 충돌
FLOOR_FK_Z: float = -0.267   # 약간의 여유 포함 (world 기준 +0.030m 클리어런스)

# ── 물리적 작업 공간 경계 ───────────────────────────────────────────
# world: x=[-1.02,+1.02] (총 204cm), z=[0, 1.18] (높이 118cm)
# FK 변환: FK_x = world_x + 0.098,  FK_z = world_z - 0.297
# Y: 테이블1·2 FK AABB 의 y 범위를 합친 뒤 WORKSPACE_MARGIN (링크 대표점 workspace_reward)
WORKSPACE_X_MIN: float = -0.922   # world x=-1.02 → FK
WORKSPACE_X_MAX: float =  1.118   # world x=+1.02 → FK
WORKSPACE_Z_MAX: float =  0.883   # world z= 1.18 → FK (천장)
WORKSPACE_MARGIN: float = 0.05    # soft 패널티 발동 거리 [m]
WORKSPACE_Y_MIN: float = float(
    min(float(TABLE1_MIN[1]), float(TABLE2_MIN[1])) - WORKSPACE_MARGIN
)
WORKSPACE_Y_MAX: float = float(
    max(float(TABLE1_MAX[1]), float(TABLE2_MAX[1])) + WORKSPACE_MARGIN
)

# 안전 마진 (이 거리 안으로 들어오면 soft penalty)
SAFE_MARGIN_TABLE: float   = 0.030   # 테이블 표면 안전 거리
SAFE_MARGIN_ROBOT2: float  = 0.035   # 로봇 2 안전 거리
SAFE_MARGIN_FLOOR: float   = 0.020   # 바닥 안전 거리

# ── 목표 샘플링 영역 (FK 좌표계) ──────────────────────────────────────
#   테이블 위 공간에서 로봇이 닿을 수 있는 범위.
#   r_shoulder_max ≈ 0.730m 기준.
#   테이블1: world y=[0.405,0.805] → FK y=[0.555,0.955] (내면 0.555)
#   테이블2: world y=[-0.875,-0.405] → FK y=[-0.725,-0.255] (내면 -0.255)

TABLE1_GOAL = {
    "x":  (-0.10,  0.38),   # 로봇 앞쪽 ±X
    "y":  ( 0.56,  0.85),   # 테이블 1 내면(0.555)~도달 가능 범위
    "z":  ( 0.11,  0.58),   # 테이블 윗면(TABLE1_TOP_Z=0.103)보다 위
}

TABLE2_GOAL = {
    "x":  (-0.10,  0.38),
    "y":  (-0.70, -0.28),   # 테이블 2 내면(-0.255)~도달 가능 범위
    "z":  ( 0.11,  0.58),
}

# ── RB3-730ES 사용자 설명서 (1.7 작업영역, 1.8 최대 가반) ───────────────
# FK link0 원점 기준: 관절1 회전축(Z) 주변 수평 거리 = sqrt(x^2+y^2)
RB3_730ES_MAX_REACH_M: float = 0.730  # 최대 작업 반경 [m]
RB3_730ES_AREA_A_RADIUS_M: float = 0.15  # 특이 영역 A: 기준축 주변 반경 [m]
# 목표 샘플링은 경계 안쪽으로 약간 여유를 두고 제외 (그레이즈 방지)
RB3_730ES_AREA_A_GOAL_MARGIN_M: float = 0.02


def tcp_xy_radius_m(p: np.ndarray) -> float:
    """FK 좌표에서 link0 수직축으로부터의 수평 거리 [m]."""
    p = np.asarray(p, dtype=np.float64).reshape(3)
    return float(np.hypot(p[0], p[1]))


def tcp_in_manual_singular_zone_xy(
    p: np.ndarray,
    *,
    radius_m: float = RB3_730ES_AREA_A_RADIUS_M,
    margin_m: float = 0.0,
) -> bool:
    """설명서 Area A: 반경 (radius_m + margin_m) 이내면 True."""
    return tcp_xy_radius_m(p) < float(radius_m) + float(margin_m)


def rb3_730es_max_payload_kg(cog_offset_m: float) -> float:
    """RB3-730ES 1.8절 그래프 근사 (플랜지–무게중심 거리 [m]).

    0~80 mm: 3 kg, 80~200 mm에서 3→1 kg 선형, 그 이후는 보수적으로 감소.
    """
    d = max(0.0, float(cog_offset_m))
    if d <= 0.08:
        return 3.0
    if d <= 0.20:
        t = (d - 0.08) / (0.20 - 0.08)
        return float(3.0 + t * (1.0 - 3.0))
    if d <= 0.30:
        return 1.0
    # 300 mm 부근 이후는 자료 없음 — 레버리지 증가에 따른 보수적 하한
    return float(max(0.15, 1.0 - (d - 0.30) * 6.0))


def singular_zone_tcp_reward(
    tcp: np.ndarray,
    *,
    radius_m: float = RB3_730ES_AREA_A_RADIUS_M,
    collision_penalty: float = 12.0,
    safety_weight: float = 0.55,
    soft_margin_m: float = 0.05,
    collision_tol_m: float = 0.0,
) -> tuple[float, bool]:
    """Area A 근접·침투 패널티. Returns (reward, hard_violation).

    hard_violation: tcp_xy 반경이 radius_m − collision_tol_m 미만 (특이구역 내부).
    """
    r = tcp_xy_radius_m(tcp)
    inner = float(radius_m) - float(collision_tol_m)
    if r < inner:
        return -float(collision_penalty), True
    outer = float(radius_m) + float(soft_margin_m)
    if r < outer:
        return -float(safety_weight) * (outer - r), False
    return 0.0, False


# ── 거리 계산 유틸 ────────────────────────────────────────────────────

def point_to_aabb_signed(p: np.ndarray,
                         box_min: np.ndarray,
                         box_max: np.ndarray) -> float:
    """점 p와 AABB 간 부호 있는 거리.

    Returns
        양수: 박스 바깥, 음수: 박스 안쪽 (침투 깊이)
    """
    d = np.maximum(box_min - p, p - box_max)   # (3,) per-axis excess
    d_out  = float(np.linalg.norm(np.maximum(d, 0.0)))  # 외부 거리
    d_in   = float(np.min(np.minimum(d, 0.0)))           # 내부 깊이 (음수)
    if d_out > 0.0:
        return d_out
    return d_in   # inside: negative value


def links_to_aabb_min_surface(
    link_pts: np.ndarray,   # (N, 3)
    link_radii: np.ndarray, # (N,)
    box_min: np.ndarray,
    box_max: np.ndarray,
) -> float:
    """로봇 링크 구체 캡슐과 AABB 간 최소 표면 거리.

    표면 거리 = center_dist - radius
    음수 = 구체가 박스 안으로 침투.
    """
    min_d = float("inf")
    for p, r in zip(link_pts, link_radii):
        d = point_to_aabb_signed(p.astype(np.float64),
                                 box_min.astype(np.float64),
                                 box_max.astype(np.float64)) - float(r)
        if d < min_d:
            min_d = d
    return min_d


def compute_ext_obstacle_dists(
    link_pts: np.ndarray,   # (7, 3)
    link_radii: np.ndarray, # (7,)
) -> tuple[float, float, float, float]:
    """외부 장애물과의 최소 표면 거리 반환 (관측 d_ext 4차원 유지).

    d_table1 / d_table2 는 각각 테이블 AABB 와 그 위 소물(y_4×2 / thong) 중
    **가장 가까운** 표면 거리(min)이다. 관측 차원은 RT2와 동일(4).

    Returns
        d_table1, d_table2, d_robot2, d_floor
        모두 음수이면 침투(충돌).
    """
    d_t1_box = links_to_aabb_min_surface(link_pts, link_radii, TABLE1_MIN, TABLE1_MAX)
    d_t2_box = links_to_aabb_min_surface(link_pts, link_radii, TABLE2_MIN, TABLE2_MAX)
    d_y4_a = links_to_aabb_min_surface(link_pts, link_radii, Y4_025_MIN, Y4_025_MAX)
    d_y4_b = links_to_aabb_min_surface(link_pts, link_radii, Y4_075_MIN, Y4_075_MAX)
    d_thong = links_to_aabb_min_surface(link_pts, link_radii, THONG_MIN, THONG_MAX)
    d_table1 = float(min(d_t1_box, d_y4_a, d_y4_b))
    d_table2 = float(min(d_t2_box, d_thong))
    d_robot2 = links_to_aabb_min_surface(link_pts, link_radii, ROBOT2_MIN, ROBOT2_MAX)

    # 바닥: 각 링크 최소 z - radius
    floor_z = float(np.min(link_pts[:, 2].astype(np.float64) - link_radii.astype(np.float64)))
    d_floor  = floor_z - FLOOR_FK_Z

    return d_table1, d_table2, d_robot2, d_floor


def any_ext_collision(d_table1: float, d_table2: float,
                      d_robot2: float, d_floor: float,
                      tol: float = -0.005) -> bool:
    """어느 외부 장애물이라도 tol 이상 침투했으면 True."""
    return min(d_table1, d_table2, d_robot2, d_floor) < tol


def ext_safety_reward(
    d_table1: float, d_table2: float,
    d_robot2: float, d_floor: float,
    *,
    collision_penalty: float = 8.0,
    safety_weight: float = 0.3,
    safe_margin_table: float = SAFE_MARGIN_TABLE,
    safe_margin_robot2: float = SAFE_MARGIN_ROBOT2,
    safe_margin_floor: float = SAFE_MARGIN_FLOOR,
    collision_tol: float = -0.005,
) -> tuple[float, bool]:
    """외부 장애물 보상 계산 (음수).

    Returns
        reward : 음수 페널티 합
        is_collision : True if any hard collision
    """
    is_coll = any_ext_collision(d_table1, d_table2, d_robot2, d_floor, tol=collision_tol)
    if is_coll:
        return -collision_penalty, True

    reward = 0.0
    for d, margin in (
        (d_table1, safe_margin_table),
        (d_table2, safe_margin_table),
        (d_robot2, safe_margin_robot2),
        (d_floor,  safe_margin_floor),
    ):
        if d < margin:
            reward -= safety_weight * (margin - d)
    return reward, False


def workspace_reward(
    link_pts: np.ndarray,   # (N, 3) — FK 좌표
    *,
    collision_penalty: float = 8.0,
    safety_weight: float = 0.3,
    margin: float = WORKSPACE_MARGIN,
    collision_tol: float = 0.0,
) -> tuple[float, bool]:
    """작업 공간 경계 위반 패널티.

    링크 점 전체: x·**y(테이블1+2 포함)**·z(천장) 박스 검사.
    Returns
        reward  : 음수 패널티 (0 이하)
        is_coll : True if 경계 밖
    """
    xs = link_pts[:, 0]
    ys = link_pts[:, 1]
    zs = link_pts[:, 2]

    d_x_min = float(np.min(xs) - WORKSPACE_X_MIN)   # 양수 = 안쪽
    d_x_max = float(WORKSPACE_X_MAX - np.max(xs))
    d_y_min = float(np.min(ys) - WORKSPACE_Y_MIN)
    d_y_max = float(WORKSPACE_Y_MAX - np.max(ys))
    d_z_max = float(WORKSPACE_Z_MAX - np.max(zs))    # 양수 = 천장 아래

    d_min = min(d_x_min, d_x_max, d_y_min, d_y_max, d_z_max)

    if d_min < -collision_tol:
        return -collision_penalty, True

    reward = 0.0
    for d in (d_x_min, d_x_max, d_y_min, d_y_max, d_z_max):
        if d < margin:
            reward -= safety_weight * (margin - d)
    return reward, False


def workspace_min_clearance_m(link_pts: np.ndarray) -> float:
    """``workspace_reward`` 와 동일 경계까지의 최소 여유 [m]. 음수면 경계 밖."""
    xs = link_pts[:, 0].astype(np.float64)
    ys = link_pts[:, 1].astype(np.float64)
    zs = link_pts[:, 2].astype(np.float64)
    d_x_min = float(np.min(xs) - WORKSPACE_X_MIN)
    d_x_max = float(WORKSPACE_X_MAX - float(np.max(xs)))
    d_y_min = float(np.min(ys) - WORKSPACE_Y_MIN)
    d_y_max = float(WORKSPACE_Y_MAX - float(np.max(ys)))
    d_z_max = float(WORKSPACE_Z_MAX - float(np.max(zs)))
    return min(d_x_min, d_x_max, d_y_min, d_y_max, d_z_max)
