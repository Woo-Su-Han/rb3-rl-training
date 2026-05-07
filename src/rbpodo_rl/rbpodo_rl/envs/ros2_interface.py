"""
ros2_interface.py — Gazebo ↔ RL 통신 인터페이스 (순수 ROS2 I/O)

역할
----
  - /joint_states 구독 → 현재 관절 각도/속도 읽기
  - /rb3_1_joint_trajectory_controller/joint_trajectory 발행 → 관절 명령 전송
  - 홈 복귀(reset_to_home), 에피소드 리셋(episode_reset, 옵션 joint_target 으로 홈 생략)
  - PLACE 등: 학습 시작 전 ``bootstrap_rb3_to_q`` 로 홈 경유 없이 목표 관절로 이동
  - Gazebo 서비스: pause/unpause/reset_simulation, set_entity_state
  - 목표 시각화: goal_marker(빨강·PLACE G1=thong 중심 TCP), place_goal2_marker(녹색·목표2)

FK 계산 / 충돌 감지 / EE 자세 계산은 모두 robot_fk_rb3.py 에서 처리.
"""

from __future__ import annotations

import time
import threading
import numpy as np

from .robot_fk_rb3 import JOINT_LIMITS  # single source of truth

# 홈 자세 [q1..q6] rad — 실제 작업 공간에 맞춘 낮은 시작 자세
HOME_Q = np.array([0.0, 0.0, -0.79, 0.0, -2.36, 0.0], dtype=np.float32)

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from std_msgs.msg import Float64MultiArray
from std_srvs.srv import Empty
from builtin_interfaces.msg import Duration
from gazebo_msgs.srv import SetEntityState, SpawnEntity, DeleteEntity
from gazebo_msgs.msg import EntityState
from geometry_msgs.msg import Pose, Twist


JOINT_NAMES = [
    "rb3_1_base", "rb3_1_shoulder", "rb3_1_elbow",
    "rb3_1_wrist1", "rb3_1_wrist2", "rb3_1_wrist3",
]

XY_JOINT_NAMES = ["xy_stage_x_joint", "xy_stage_y_joint"]


class ROS2Interface(Node):
    """
    Gazebo ↔ RL 통신 노드.

    - 관절 상태 읽기 / 관절 명령 전송 만 담당.
    - FK, 충돌 감지, 자세 오차 등은 robot_fk_rb3.py에서 처리.
    """

    def __init__(self):
        super().__init__("rbpodo_rl_interface")

        self._joint_pos = np.zeros(6, dtype=np.float32)
        self._joint_vel = np.zeros(6, dtype=np.float32)
        self._lock = threading.Lock()
        self._joint_received = False
        # XY 스테이지 조인트 상태 (joint_states 에 포함됨)
        self._xy_pos: list[float] = [0.0, 0.0]

        # ── 구독 / 발행 ──────────────────────────────────────────
        # joint_state_broadcaster 는 BEST_EFFORT QoS로 발행 → 동일 QoS로 구독
        self.create_subscription(
            JointState, "/joint_states", self._joint_cb, qos_profile_sensor_data
        )
        self._traj_pub = self.create_publisher(
            JointTrajectory,
            "/rb3_1_joint_trajectory_controller/joint_trajectory",
            10,
        )
        self._xy_stage_pub = self.create_publisher(
            Float64MultiArray,
            "/xy_stage_controller/commands",
            10,
        )

        # ── Gazebo 서비스 ─────────────────────────────────────────
        self._reset_cli   = self.create_client(Empty, "/reset_simulation")
        self._pause_cli   = self.create_client(Empty, "/pause_physics")
        self._unpause_cli = self.create_client(Empty, "/unpause_physics")
        self._set_ent_cli = self.create_client(SetEntityState, "/set_entity_state")
        self._spawn_cli   = self.create_client(SpawnEntity, "/spawn_entity")
        self._delete_cli  = self.create_client(DeleteEntity, "/delete_entity")

        self._marker_spawned = False
        self._place_goal2_marker_spawned = False
        self._place_endpoint_marker_spawned = [False, False]

        self.get_logger().info("ROS2Interface 초기화 완료")

    # ── 콜백 ─────────────────────────────────────────────────────

    def _joint_cb(self, msg: JointState):
        with self._lock:
            for i, name in enumerate(JOINT_NAMES):
                if name in msg.name:
                    idx = msg.name.index(name)
                    self._joint_pos[i] = msg.position[idx]
                    if msg.velocity:
                        self._joint_vel[i] = msg.velocity[idx]
            for i, name in enumerate(XY_JOINT_NAMES):
                if name in msg.name:
                    self._xy_pos[i] = msg.position[msg.name.index(name)]
            self._joint_received = True

    # ── 읽기 ─────────────────────────────────────────────────────

    def get_joint_pos(self) -> np.ndarray:
        """현재 관절 각도 (6,) 복사본."""
        with self._lock:
            return self._joint_pos.copy()

    def get_joint_vel(self) -> np.ndarray:
        """현재 관절 속도 (6,) 복사본."""
        with self._lock:
            return self._joint_vel.copy()

    def get_joint_state(self) -> tuple[np.ndarray, np.ndarray]:
        """(joint_pos, joint_vel) 동시 스냅샷."""
        with self._lock:
            return self._joint_pos.copy(), self._joint_vel.copy()

    # ── 대기 ─────────────────────────────────────────────────────

    def wait_for_joint_states(self, timeout: float = 5.0) -> bool:
        start = time.time()
        while not self._joint_received:
            if time.time() - start > timeout:
                self.get_logger().error("joint_states 수신 타임아웃")
                return False
            time.sleep(0.05)
        return True

    # ── 쓰기 ─────────────────────────────────────────────────────

    def send_joint_positions(
        self,
        positions: np.ndarray,
        duration_sec: float = 0.5,
    ):
        """관절 위치 명령 전송 (joint_limits 클리핑 포함)."""
        positions = np.clip(
            np.asarray(positions, dtype=np.float32),
            JOINT_LIMITS[:, 0],
            JOINT_LIMITS[:, 1],
        )
        msg = JointTrajectory()
        msg.joint_names = JOINT_NAMES
        pt = JointTrajectoryPoint()
        pt.positions = positions.tolist()
        pt.time_from_start = Duration(
            sec=int(duration_sec),
            nanosec=int((duration_sec % 1) * 1_000_000_000),
        )
        msg.points = [pt]
        self._traj_pub.publish(msg)

    def wait_for_joint_target(
        self,
        target: np.ndarray,
        *,
        tolerance_rad: float = 0.04,
        timeout_sec: float = 8.0,
        poll_sec: float = 0.05,
    ) -> bool:
        """궤적 실행 후 실제 관절이 target 근처에 올 때까지 대기 (WP 등에서 미도달 방지).

        tolerance_rad: 관절당 허용 오차 [rad]. move_duration 이 짧으면 컨트롤러가
        시간 내에 못 끝내서 다음 스텝이 겹치는 현상을 막기 위해 사용.
        """
        target = np.clip(
            np.asarray(target, dtype=np.float32),
            JOINT_LIMITS[:, 0],
            JOINT_LIMITS[:, 1],
        )
        err = float("inf")
        start = time.time()
        while time.time() - start < timeout_sec:
            with self._lock:
                err = float(np.max(np.abs(self._joint_pos - target)))
            if err < tolerance_rad:
                return True
            time.sleep(poll_sec)
        # DEBUG 수준 로그: 리셋 타임아웃은 정상 운용 중 발생 가능한 이벤트이므로
        # WARN으로 출력하면 rich progress bar 가 재렌더링돼 줄 복사 현상이 생긴다.
        self.get_logger().debug(
            f"wait_for_joint_target 타임아웃: max_err={err:.3f} rad (tol={tolerance_rad})"
        )
        return False

    def send_joint_delta(self, delta: np.ndarray, duration_sec: float = 0.1):
        """현재 위치 기준으로 delta만큼 이동."""
        with self._lock:
            current = self._joint_pos.copy()
        self.send_joint_positions(current + delta, duration_sec)

    def reset_to_home(
        self,
        duration_sec: float = 2.0,
        tolerance: float = 0.10,
        timeout: float = 8.0,
        unpause_before_wait: bool = False,
    ) -> bool:
        """홈 자세(HOME_Q)로 이동 후 도달 확인.

        unpause_before_wait=True 이면 궤적 전송 전에 unpause 한다.
        (physics 정지 중에 보낸 명령은 컨트롤러가 무시할 수 있으므로
         항상 unpause → 명령 → 대기 순서로 수행)
        """
        if unpause_before_wait:
            self.unpause_physics()
            time.sleep(0.06)          # physics 안정화 대기
        self.send_joint_positions(HOME_Q, duration_sec)
        start = time.time()
        while time.time() - start < timeout:
            with self._lock:
                current = self._joint_pos.copy()
            if np.all(np.abs(current - HOME_Q) < tolerance):
                return True
            time.sleep(0.05)
        # 타임아웃은 정상 운용 중 발생 가능 → WARN 대신 DEBUG.
        # (WARN 은 rich progress bar 를 재렌더링해 줄이 복사되는 현상을 유발)
        self.get_logger().debug(
            f"reset_to_home 타임아웃: max_err={np.max(np.abs(current - HOME_Q)):.3f} rad"
        )
        return False

    def bootstrap_rb3_to_q(
        self,
        q_target: np.ndarray,
        *,
        duration_floor: float = 0.38,
        tolerance_rad: float = 0.12,
        timeout_sec: float = 25.0,
    ) -> bool:
        """학습/평가 시작 전 1회: rb3 관절을 ``q_target`` 으로 맞춤 (HOME 경유 없음).

        Gazebo가 기본 홈에 있어도 첫 ``env.reset`` 전에 호출하면 첫 에피소드가 곧바로 G1 근처에서 시작.
        """
        tgt = np.clip(
            np.asarray(q_target, dtype=np.float32).reshape(6),
            JOINT_LIMITS[:, 0],
            JOINT_LIMITS[:, 1],
        ).astype(np.float32)
        q_curr = self.get_joint_pos()
        max_err = float(np.max(np.abs(q_curr - tgt)))
        dur = max(float(duration_floor), max_err * 1.0 + 1.0)
        if max_err < 0.10:
            dur = min(dur, 0.52)
        self.unpause_physics()
        time.sleep(0.06)
        self.send_joint_positions(tgt, float(dur))
        return self.wait_for_joint_target(
            tgt,
            tolerance_rad=float(tolerance_rad),
            timeout_sec=float(timeout_sec),
        )

    def reset_xy_stage(
        self,
        x: float = 0.0,
        y: float = 0.0,
        timeout: float = 8.0,
        tol: float = 0.005,
    ) -> bool:
        """XY 스테이지를 지정 위치(기본 원점)로 이동.

        /xy_stage_controller/commands 토픽에 [x, y] (m) 발행.
        joint_states 에서 xy_stage_x_joint, xy_stage_y_joint 수렴 확인.
        """
        msg = Float64MultiArray()
        msg.data = [float(x), float(y)]
        for _ in range(10):
            self._xy_stage_pub.publish(msg)
            time.sleep(0.05)

        # /joint_states 의 xy_stage 조인트 수렴 확인
        target = [float(x), float(y)]
        start = time.time()
        while time.time() - start < timeout:
            with self._lock:
                cur = list(self._xy_pos)
            errs = [abs(cur[i] - target[i]) for i in range(2)]
            if all(e < tol for e in errs):
                self.get_logger().info(
                    f"XY 스테이지 이동 완료: x={cur[0]:.4f}, y={cur[1]:.4f}"
                )
                return True
            time.sleep(0.05)

        self.get_logger().warn(
            f"reset_xy_stage 타임아웃 (목표 x={x:.3f}, y={y:.3f})"
        )
        return True  # 타임아웃이어도 명령은 발행됐으므로 True 반환

    # ── 에피소드 리셋 ─────────────────────────────────────────────

    def episode_reset(
        self,
        object_poses: dict | None = None,
        home_duration: float = 1.5,
        home_tolerance: float = 0.10,
        joint_target: np.ndarray | None = None,
    ) -> bool:
        """
        에피소드 리셋:
          1. (선택) 물체 위치 리셋 (pause → set_entity_state)
          2a. ``joint_target`` 이 있으면: unpause → 해당 관절로 궤적 (홈 경유 없음)
          2b. 없으면: 홈 복귀 (HOME_Q)

        [순서 중요]
        step() 끝에서 pause_physics() 됨.
        → unpause FIRST → trajectory 전송 → 대기
        (physics 정지 중 trajectory 를 보내면 컨트롤러가 무시하는 경우가 있어
         타임아웃이 반복되던 문제의 근본 원인)

        home_duration은 최솟값으로만 사용되며, 실제 duration은 현재 관절과
        목표(``joint_target`` 또는 HOME_Q) 사이 최대 오차에 비례해 동적으로 결정됨.
        """
        if object_poses:
            self.pause_physics()
            for name, (x, y, z) in object_poses.items():
                self.set_object_pose(name, x, y, z)
        q_curr = self.get_joint_pos()
        if joint_target is not None:
            tgt = np.clip(
                np.asarray(joint_target, dtype=np.float32).reshape(6),
                JOINT_LIMITS[:, 0],
                JOINT_LIMITS[:, 1],
            ).astype(np.float32)
            max_err = float(np.max(np.abs(q_curr - tgt)))
            dyn_duration = max(float(home_duration), max_err * 1.0 + 1.2)
            if max_err < 0.10:
                dyn_duration = min(dyn_duration, 0.55)
            dyn_timeout = float(dyn_duration) + 5.0
            self.unpause_physics()
            time.sleep(0.06)
            self.send_joint_positions(tgt, float(dyn_duration))
            return self.wait_for_joint_target(
                tgt,
                tolerance_rad=float(home_tolerance),
                timeout_sec=dyn_timeout + 3.0,
            )
        max_err = float(np.max(np.abs(q_curr - HOME_Q)))
        dyn_duration = max(home_duration, max_err * 1.0 + 1.2)
        dyn_timeout = dyn_duration + 5.0
        return self.reset_to_home(
            dyn_duration, home_tolerance,
            timeout=dyn_timeout,
            unpause_before_wait=True,
        )

    # ── Gazebo 서비스 ─────────────────────────────────────────────

    def _call_empty(self, client, timeout: float = 3.0) -> bool:
        # RCL 컨텍스트 무효화(shutdown 중) 시 크래시 방지 — 조용히 False 반환
        try:
            if not client.wait_for_service(timeout_sec=timeout):
                self.get_logger().warn(f"서비스 대기 타임아웃: {client.srv_name}")
                return False
            future = client.call_async(Empty.Request())
            start = time.time()
            while not future.done():
                if time.time() - start > timeout:
                    return False
                time.sleep(0.02)
            return True
        except Exception as e:
            # rcl context invalid, ExternalShutdownException 등 ROS2 종료 중 예외 무시
            try:
                self.get_logger().warn(f"_call_empty 예외 무시: {e}")
            except Exception:
                pass
            return False

    def pause_physics(self)   -> bool: return self._call_empty(self._pause_cli)
    def unpause_physics(self) -> bool: return self._call_empty(self._unpause_cli)

    def set_object_pose(
        self,
        name: str,
        x: float, y: float, z: float,
        timeout: float = 3.0,
    ) -> bool:
        if not self._set_ent_cli.wait_for_service(timeout_sec=timeout):
            return False
        req = SetEntityState.Request()
        req.state = EntityState()
        req.state.name = name
        req.state.pose = Pose()
        req.state.pose.position.x = float(x)
        req.state.pose.position.y = float(y)
        req.state.pose.position.z = float(z)
        req.state.pose.orientation.w = 1.0
        req.state.twist = Twist()
        future = self._set_ent_cli.call_async(req)
        start = time.time()
        while not future.done():
            if time.time() - start > timeout:
                return False
            time.sleep(0.02)
        return bool(future.result().success)

    # ── 목표 마커 ─────────────────────────────────────────────────

    _MARKER_SDF = """<?xml version='1.0'?>
<sdf version='1.6'>
  <model name='goal_marker'>
    <static>false</static>
    <link name='link'>
      <kinematic>true</kinematic>
      <visual name='visual'>
        <geometry><sphere><radius>0.05</radius></sphere></geometry>
        <material>
          <ambient>1 0 0 0.7</ambient>
          <diffuse>1 0.1 0.1 0.7</diffuse>
          <emissive>0.4 0 0 1</emissive>
        </material>
      </visual>
    </link>
  </model>
</sdf>"""

    def spawn_goal_marker(
        self,
        x: float = 0.0, y: float = 0.0, z: float = 0.3,
        timeout: float = 5.0,
    ) -> bool:
        """Gazebo에 목표 위치 마커(빨간 구체) 최초 1회 스폰."""
        if self._marker_spawned:
            return True
        if not self._spawn_cli.wait_for_service(timeout_sec=timeout):
            self.get_logger().warn("spawn_entity 서비스 없음 — 마커 스킵")
            return False
        req = SpawnEntity.Request()
        req.name = "goal_marker"
        req.xml  = self._MARKER_SDF
        req.initial_pose = Pose()
        req.initial_pose.position.x = float(x)
        req.initial_pose.position.y = float(y)
        req.initial_pose.position.z = float(z)
        req.initial_pose.orientation.w = 1.0
        req.reference_frame = "world"
        future = self._spawn_cli.call_async(req)
        start = time.time()
        while not future.done():
            if time.time() - start > timeout:
                self.get_logger().warn("spawn_goal_marker 타임아웃")
                return False
            time.sleep(0.02)
        if future.result().success:
            self._marker_spawned = True
            self.get_logger().info("goal_marker 스폰 완료")
            return True
        msg = future.result().status_message or ""
        if "already exists" in msg.lower():
            self._marker_spawned = True
            self.get_logger().info("goal_marker 이미 존재 — 이동 모드로 전환")
            return True
        self.get_logger().warn(f"goal_marker 스폰 실패: {msg}")
        return False

    def _delete_goal_marker(self, timeout: float = 3.0) -> bool:
        """목표 마커 삭제."""
        if not self._delete_cli.wait_for_service(timeout_sec=timeout):
            self.get_logger().warn("delete_entity 서비스 없음")
            return False
        req = DeleteEntity.Request()
        req.name = "goal_marker"
        future = self._delete_cli.call_async(req)
        start = time.time()
        while not future.done():
            if time.time() - start > timeout:
                return False
            time.sleep(0.02)
        res = future.result()
        if res.success:
            self._marker_spawned = False
            return True
        self.get_logger().warn(f"delete_goal_marker 실패: {res.status_message}")
        return False

    def move_goal_marker(self, x: float, y: float, z: float) -> bool:
        """목표 마커를 새 위치로 이동 (SetEntityState, kinematic이라 고정됨)."""
        if not self._marker_spawned:
            return False
        return self.set_object_pose("goal_marker", x, y, z)

    # ── demo7_place 목표2(플레이스 도착) 마커 ───────────────────────

    _PLACE_GOAL2_MARKER_SDF = """<?xml version='1.0'?>
<sdf version='1.6'>
  <model name='place_goal2_marker'>
    <static>false</static>
    <link name='link'>
      <kinematic>true</kinematic>
      <visual name='visual'>
        <geometry><sphere><radius>0.018</radius></sphere></geometry>
        <material>
          <ambient>0 0.85 0.15 0.75</ambient>
          <diffuse>0.2 1 0.25 0.8</diffuse>
          <emissive>0 0.35 0 1</emissive>
        </material>
      </visual>
    </link>
  </model>
</sdf>"""

    def spawn_place_goal2_marker(
        self,
        x: float = 0.0, y: float = 0.0, z: float = 0.3,
        timeout: float = 5.0,
    ) -> bool:
        """Gazebo에 목표2(플레이스 도착) 마커(녹색 구체) 최초 1회 스폰."""
        if self._place_goal2_marker_spawned:
            return True
        if not self._spawn_cli.wait_for_service(timeout_sec=timeout):
            self.get_logger().warn("spawn_entity 서비스 없음 — place_goal2_marker 스킵")
            return False
        req = SpawnEntity.Request()
        req.name = "place_goal2_marker"
        req.xml = self._PLACE_GOAL2_MARKER_SDF
        req.initial_pose = Pose()
        req.initial_pose.position.x = float(x)
        req.initial_pose.position.y = float(y)
        req.initial_pose.position.z = float(z)
        req.initial_pose.orientation.w = 1.0
        req.reference_frame = "world"
        future = self._spawn_cli.call_async(req)
        start = time.time()
        while not future.done():
            if time.time() - start > timeout:
                self.get_logger().warn("spawn_place_goal2_marker 타임아웃")
                return False
            time.sleep(0.02)
        if future.result().success:
            self._place_goal2_marker_spawned = True
            self.get_logger().info("place_goal2_marker 스폰 완료")
            return True
        msg = future.result().status_message or ""
        if "already exists" in msg.lower():
            self._place_goal2_marker_spawned = True
            self.get_logger().info("place_goal2_marker 이미 존재 — 이동 모드로 전환")
            return True
        self.get_logger().warn(f"place_goal2_marker 스폰 실패: {msg}")
        return False

    def _delete_place_goal2_marker(self, timeout: float = 3.0) -> bool:
        if not self._delete_cli.wait_for_service(timeout_sec=timeout):
            return False
        req = DeleteEntity.Request()
        req.name = "place_goal2_marker"
        future = self._delete_cli.call_async(req)
        start = time.time()
        while not future.done():
            if time.time() - start > timeout:
                return False
            time.sleep(0.02)
        res = future.result()
        if res.success:
            self._place_goal2_marker_spawned = False
            return True
        return False

    def move_place_goal2_marker(self, x: float, y: float, z: float) -> bool:
        if not self._place_goal2_marker_spawned:
            return False
        return self.set_object_pose("place_goal2_marker", x, y, z)

    _PLACE_ENDPOINT_MARKER_SDF = """<?xml version='1.0'?>
<sdf version='1.6'>
  <model name='{name}'>
    <static>false</static>
    <link name='link'>
      <kinematic>true</kinematic>
      <visual name='visual'>
        <geometry><sphere><radius>0.015</radius></sphere></geometry>
        <material>
          <ambient>0.05 0.45 1.0 0.8</ambient>
          <diffuse>0.1 0.65 1.0 0.85</diffuse>
          <emissive>0.0 0.15 0.55 1</emissive>
        </material>
      </visual>
    </link>
  </model>
</sdf>"""

    def spawn_place_endpoint_marker(
        self,
        idx: int,
        x: float = 0.0, y: float = 0.0, z: float = 0.3,
        timeout: float = 5.0,
    ) -> bool:
        """Gazebo에 PLACE 양끝 목표 마커(파란 구체)를 스폰."""
        idx = int(idx)
        if idx not in (0, 1):
            return False
        if self._place_endpoint_marker_spawned[idx]:
            return True
        if not self._spawn_cli.wait_for_service(timeout_sec=timeout):
            self.get_logger().warn("spawn_entity 서비스 없음 — endpoint_marker 스킵")
            return False
        name = f"place_endpoint_marker_{idx}"
        req = SpawnEntity.Request()
        req.name = name
        req.xml = self._PLACE_ENDPOINT_MARKER_SDF.format(name=name)
        req.initial_pose = Pose()
        req.initial_pose.position.x = float(x)
        req.initial_pose.position.y = float(y)
        req.initial_pose.position.z = float(z)
        req.initial_pose.orientation.w = 1.0
        req.reference_frame = "world"
        future = self._spawn_cli.call_async(req)
        start = time.time()
        while not future.done():
            if time.time() - start > timeout:
                self.get_logger().warn(f"{name} 스폰 타임아웃")
                return False
            time.sleep(0.02)
        if future.result().success:
            self._place_endpoint_marker_spawned[idx] = True
            return True
        msg = future.result().status_message or ""
        if "already exists" in msg.lower():
            self._place_endpoint_marker_spawned[idx] = True
            return True
        self.get_logger().warn(f"{name} 스폰 실패: {msg}")
        return False

    def move_place_endpoint_marker(self, idx: int, x: float, y: float, z: float) -> bool:
        idx = int(idx)
        if idx not in (0, 1) or not self._place_endpoint_marker_spawned[idx]:
            return False
        return self.set_object_pose(f"place_endpoint_marker_{idx}", x, y, z)

    def reset_simulation(self, timeout: float = 10.0) -> bool:
        """
        전체 Gazebo 시뮬레이션 리셋 (느림 ~1분).
        에피소드 리셋은 episode_reset() 을 사용할 것.
        """
        self.get_logger().warn("reset_simulation 호출 — 완료까지 수십 초 소요")
        if not self._reset_cli.wait_for_service(timeout_sec=timeout):
            self.get_logger().error("/reset_simulation 서비스 없음")
            return False
        future = self._reset_cli.call_async(Empty.Request())
        start = time.time()
        while not future.done():
            if time.time() - start > timeout:
                return False
            time.sleep(0.05)
        time.sleep(1.5)
        with self._lock:
            self._joint_received = False
        return self.wait_for_joint_states(timeout=max(timeout, 10.0))
