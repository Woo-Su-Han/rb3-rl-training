#!/usr/bin/env python3
"""demo7 pick-and-place with RL-generated PLACE joint trajectory.

This file intentionally keeps ``demo7_pick_and_place.py`` unchanged and reuses its
vision, pick, gripper, and PLC logic.  After STEP 5 (pick up), the PLACE motion
is replaced:

    pick-up world pose + pre-descent/place-down world pose -> RL policy -> q[6] trajectory -> MoveJ

Safety default:
    RL_EXECUTE_JOINT_TRAJ = False

Set it to True only after verifying the printed trajectory on the real cell.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import rclpy
from rclpy.action import ActionClient

from rbpodo_msgs.action import MoveJ

from rbpodo_rl.demo7_pick_and_place import *  # noqa: F403 - reuse original demo utilities
from rbpodo_rl import demo7_pick_and_place as base_demo
from rbpodo_rl.envs.robot_fk_rb3 import JOINT_LIMITS
from rbpodo_rl.envs.single_robot_env import RobotReachEnv
from rbpodo_rl.train import _stage_env_kwargs


# ============================================================
# RL PLACE integration settings
# ============================================================

REPO_ROOT = Path(__file__).resolve().parents[3]

RL_MODEL_PATH = os.environ.get(
    "RB3_PLACE_RL_MODEL",
    str(REPO_ROOT / "runs" / "sac_PLACE_seed42_20260430_021630" / "final_model.zip"),
)

# Keep disabled until action/service checks and a dry trajectory inspection pass.
RL_EXECUTE_JOINT_TRAJ = os.environ.get("RB3_EXECUTE_RL_TRAJ", "0").lower() in ("1", "true", "yes")

USE_RL_PLACE_DOWN = os.environ.get("RB3_USE_RL_PLACE_DOWN", "1").lower() in ("1", "true", "yes")
RL_MAX_STEPS = 420
RL_MOVEJ_ACTION = "/robot1/rbpodo_hardware/move_j"
RL_MOVEJ_SPEED_DEG_S = 8.0
RL_MOVEJ_ACCEL_DEG_S2 = 8.0
RL_MOVEJ_WAIT_START_SEC = 5.0

# RL target after pick-up:
#   "approach" -> target the pose above the final place point, before descending.
#   "down"     -> target the final place-down pose.
RL_PLACE_TARGET_MODE = os.environ.get("RB3_PLACE_TARGET_MODE", "approach").strip().lower()

# If the real MoveL/world coordinate frame differs from the training FK frame,
# calibrate these values.  Identity is correct only when real world == training FK.
REAL_WORLD_TO_FK_R = np.eye(3, dtype=np.float64)
REAL_WORLD_TO_FK_T_M = np.zeros(3, dtype=np.float64)

# Existing MoveL feedback usually reports joint angles in degrees.  Change only if
# your hardware feedback is confirmed to be radians.
FEEDBACK_JOINT_UNIT = "deg"  # "deg" | "rad"


def _as_np6(values: Any, *, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size < 6:
        raise RuntimeError(f"{name} must have at least 6 values, got {arr.size}: {values}")
    return arr[:6].astype(np.float64)


def _feedback_joint_to_rad(jnt_ang: Any) -> np.ndarray:
    q = _as_np6(jnt_ang, name="feedback joint angle")
    if FEEDBACK_JOINT_UNIT.lower().startswith("deg"):
        q = np.radians(q)
    return np.clip(q, JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1]).astype(np.float32)


def _world_pose_mmdeg_to_fk_goal_m(world_pose_mm_deg: Any) -> np.ndarray:
    """Convert real world MoveL pose position to the training FK position frame."""
    p = _as_np6(world_pose_mm_deg, name="world pose")[:3] / 1000.0
    return (REAL_WORLD_TO_FK_R @ p + REAL_WORLD_TO_FK_T_M).astype(np.float32)


def _select_rl_place_target(place_info: dict[str, Any]) -> tuple[list[float], str]:
    """Choose which world pose is presented to the RL policy as the G2 target."""
    mode = RL_PLACE_TARGET_MODE
    if mode in ("approach", "pre_down", "predown", "above"):
        return list(place_info["place_approach"]), "place_approach"
    if mode in ("down", "place_down", "final"):
        return list(place_info["place_down"]), "place_down"
    raise RuntimeError(
        f"Unsupported RB3_PLACE_TARGET_MODE={RL_PLACE_TARGET_MODE!r}. "
        "Use 'approach' or 'down'."
    )


def _sync_env_place_state(env: RobotReachEnv, q_rad: np.ndarray, goal_fk_m: np.ndarray) -> None:
    """Put the no-ROS training env into the real pick-up state and G2 place goal."""
    q = np.clip(np.asarray(q_rad, dtype=np.float32).reshape(6), JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1])
    env._q = q.copy()
    tcp, tcp_R, _, lpts, lradii = env._fk(env._q)
    env._tcp = tcp
    env._tcp_R = tcp_R

    goal = np.asarray(goal_fk_m, dtype=np.float32).reshape(3)
    task = env._task_position(tcp, tcp_R)
    env._goal_g1 = task.astype(np.float32).copy()
    env._goal_g2 = goal.copy()
    env._goal = goal.copy()
    env._goal_R = env._goal_R_g2.copy()
    if env.demo7_use_safe_region:
        env._demo7_phase = "sector_exit" if env.demo7_forbid_start_clock_sector else "base_turn"
    else:
        env._demo7_phase = "final"
    env._step_count = 0
    env._dq_prev[:] = 0.0

    env._prev_dist = env._tcp_goal_distance_m(env._goal, tcp, tcp_R)
    env._demo7_prev_safe_score = 0.0
    env._demo7_prev_base_heading_err = env._demo7_base_heading_error(task, env._goal_g2)
    env._demo7_start_base_q = float(env._q[0])
    env._demo7_prev_base_turn_progress = env._demo7_base_turn_progress(float(env._q[0]))
    env._demo7_prev_sector_exit_score = env._demo7_sector_exit_score(task)
    env._demo7_start_wrist3_q = float(env._q[5])
    env._demo7_prev_final_xy_dist = float(np.linalg.norm(goal[:2].astype(np.float64) - task[:2].astype(np.float64)))
    env._demo7_prev_final_x_abs = float(abs(float(goal[0]) - float(task[0])))
    env._demo7_prev_final_y_abs = float(abs(float(goal[1]) - float(task[1])))
    env._demo7_prev_final_z_abs = float(abs(float(goal[2]) - float(task[2])))
    env._demo7_prev_final_near_score = env._demo7_final_near_score(env._prev_dist)
    env._demo7_prev_endpoint_dist = env._demo7_endpoint_pair_dist(tcp, tcp_R)
    env._last_success = False

    # Build one observation now to fail early if the model/env observation shape differs.
    obs = env._make_obs(env._q, tcp, env._goal, lpts, lradii)
    if obs.shape != env.observation_space.shape:
        raise RuntimeError(f"obs shape mismatch: obs={obs.shape}, space={env.observation_space.shape}")


def rl_plan_joint_trajectory(
    *,
    start_world_pose_mm_deg: Any,
    start_joint_feedback: Any,
    end_world_pose_mm_deg: Any,
    model_path: str = RL_MODEL_PATH,
    max_steps: int = RL_MAX_STEPS,
    deterministic: bool = True,
) -> tuple[list[list[float]], dict[str, Any]]:
    """Generate a PLACE joint trajectory with the trained SAC policy.

    Args:
        start_world_pose_mm_deg: MoveL/world pose at policy start. Logged for traceability.
        start_joint_feedback: current hardware feedback joint angles, usually degrees.
        end_world_pose_mm_deg: MoveL/world target pose. Only xyz is used as RL G2.

    Returns:
        trajectory_rad: list of q[6] in radians.
        debug: planning summary.
    """
    try:
        from stable_baselines3 import SAC
    except Exception as exc:
        raise RuntimeError("stable_baselines3 is required to load the PLACE RL model") from exc

    q0 = _feedback_joint_to_rad(start_joint_feedback)
    goal_fk = _world_pose_mmdeg_to_fk_goal_m(end_world_pose_mm_deg)
    model = SAC.load(model_path, device="cpu")

    env = RobotReachEnv(ros=None, seed=42, **_stage_env_kwargs("PLACE"))
    env.reset()
    _sync_env_place_state(env, q0, goal_fk)
    start_phase = env._demo7_phase

    trajectory: list[list[float]] = []
    last_info: dict[str, Any] = {}
    for _ in range(int(max_steps)):
        tcp, tcp_R, _, lpts, lradii = env._fk(env._q)
        env._tcp = tcp
        env._tcp_R = tcp_R
        obs = env._make_obs(env._q, tcp, env._goal, lpts, lradii)
        action, _state = model.predict(obs, deterministic=deterministic)
        _obs, _reward, terminated, truncated, info = env.step(action)
        trajectory.append(env._q.astype(float).tolist())
        last_info = dict(info)
        if terminated or truncated:
            break

    debug = {
        "model_path": model_path,
        "start_world_pose_mm_deg": [float(v) for v in _as_np6(start_world_pose_mm_deg, name="start pose")],
        "end_world_pose_mm_deg": [float(v) for v in _as_np6(end_world_pose_mm_deg, name="end pose")],
        "target_place_down_world_mm_deg": [float(v) for v in _as_np6(end_world_pose_mm_deg, name="end pose")],
        "target_place_down_fk_m": goal_fk.astype(float).tolist(),
        "start_q_rad": q0.astype(float).tolist(),
        "start_phase": start_phase,
        "steps": len(trajectory),
        "last_info": last_info,
    }
    return trajectory, debug


class RLRobotClient(base_demo.RobotClient):
    """Original RobotClient plus MoveJ and RL PLACE trajectory execution."""

    def __init__(self):
        super().__init__()
        self._move_j_client = ActionClient(self, MoveJ, RL_MOVEJ_ACTION)

    def move_j_and_wait(
        self,
        q_rad: Any,
        *,
        speed: float = RL_MOVEJ_SPEED_DEG_S,
        acceleration: float = RL_MOVEJ_ACCEL_DEG_S2,
        wait_start: float = RL_MOVEJ_WAIT_START_SEC,
    ):
        self.get_logger().info(f"Waiting for action server: {RL_MOVEJ_ACTION}")
        if not self._move_j_client.wait_for_server(timeout_sec=5.0):
            raise RuntimeError(f"Action server not available: {RL_MOVEJ_ACTION}")

        q_deg = np.degrees(np.asarray(q_rad, dtype=np.float64).reshape(6))
        goal_msg = MoveJ.Goal()
        goal_msg.joint = [float(v) for v in q_deg]
        goal_msg.speed = float(speed)
        goal_msg.acceleration = float(acceleration)
        goal_msg.time_for_waiting_start = float(wait_start)

        print("\n====================================================")
        print("[SEND GOAL - MOVE_J FROM RL]")
        print("Target joint [deg] =", fmt6(goal_msg.joint))  # noqa: F405
        print(f"speed={speed}, acceleration={acceleration}, wait_start={wait_start}")
        print("====================================================")

        send_goal_future = self._move_j_client.send_goal_async(
            goal_msg,
            feedback_callback=self.feedback_callback,
        )
        rclpy.spin_until_future_complete(self, send_goal_future)
        goal_handle = send_goal_future.result()
        if goal_handle is None:
            raise RuntimeError("Failed to send move_j goal.")
        if not goal_handle.accepted:
            raise RuntimeError("move_j goal was rejected by server.")

        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)
        result_wrap = result_future.result()
        if result_wrap is None:
            raise RuntimeError("No result returned from move_j action.")
        return result_wrap.result

    def execute_rl_joint_trajectory(self, trajectory_rad: list[list[float]]) -> None:
        if not RL_EXECUTE_JOINT_TRAJ:
            print("[RL PLACE] RL_EXECUTE_JOINT_TRAJ=False, trajectory generated but not executed.")
            print("[RL PLACE] Set RL_EXECUTE_JOINT_TRAJ=True after verifying the printed plan.")
            raise RuntimeError("RL trajectory execution disabled by safety switch")
        for step_i, q in enumerate(trajectory_rad, start=1):
            print(f"[RL PLACE] MoveJ step {step_i}/{len(trajectory_rad)}")
            self.move_j_and_wait(q)
            time.sleep(0.02)


def main():
    with open(HANDEYE_PATH, "r", encoding="utf-8") as f:  # noqa: F405
        handeye = json.load(f)
    T_link0_cam = np.array(handeye["T_link0_cam"], dtype=np.float64)

    if len(PLACE_APPROACH_POINTS_MM_DEG) < TARGET_COUNT:  # noqa: F405
        print("[ERROR] PLACE_APPROACH_POINTS_MM_DEG 개수가 TARGET_COUNT보다 적어.")
        sys.exit(1)

    if ENABLE_XY_LINEAR_STAGE and len(XY_LINEAR_STAGE_PLACE_POSITIONS_MM) < TARGET_COUNT:  # noqa: F405
        print("[ERROR] XY_LINEAR_STAGE_PLACE_POSITIONS_MM 개수가 TARGET_COUNT보다 적어.")
        sys.exit(1)

    rclpy.init()
    node = RLRobotClient()
    prefetcher = VisionPrefetcher()  # noqa: F405
    all_results: list[dict[str, Any]] = []

    try:
        if not DRY_RUN and ENABLE_XY_LINEAR_STAGE:  # noqa: F405
            print("\n=== PLC / XY LINEAR STAGE INIT ===")
            if not node.connect_plc_and_enable_auto():
                raise RuntimeError("Failed to initialize PLC / XY linear stage")

        if not DRY_RUN:  # noqa: F405
            print("\n=== Move to VISION_WAIT (FIRST ONLY) ===")
            node.move_l_and_wait(VISION_WAIT_POINT_MM_DEG)  # noqa: F405

        print("\n=== INITIAL VISION (ITEM 1) ===")
        features, color_img, depth_m, depth_intrin, annot, preview_img, saved_info = wait_for_valid_vision_result(  # noqa: F405
            capture_idx=0,
            visualize=False,
        )
        next_cycle_plan = build_cycle_plan_from_features(T_link0_cam, features, 0)  # noqa: F405
        next_preview_img = preview_img
        next_saved_info = saved_info

        for idx in range(TARGET_COUNT):  # noqa: F405
            print(f"\n================ ITEM {idx + 1} / {TARGET_COUNT} ================\n")  # noqa: F405
            current_cycle_plan = next_cycle_plan
            current_preview_img = next_preview_img
            current_saved_info = next_saved_info

            if VISUALIZE:  # noqa: F405
                show_selection_preview_blocking(current_preview_img, idx + 1, TARGET_COUNT)  # noqa: F405

            features = current_cycle_plan["features"]
            pick_info = current_cycle_plan["pick_info"]
            place_info = current_cycle_plan["place_info"]

            print(f"=== ITEM {idx + 1}: Planned points ===")
            print("APPROACH      :", fmt6(pick_info["approach_point"]))  # noqa: F405
            print("PRE_WOBBLE    :", fmt6(pick_info["pre_wobble_point"]))  # noqa: F405
            print("PICK          :", fmt6(pick_info["pick_point"]))  # noqa: F405
            print("PICK_UP       :", fmt6(pick_info["pick_up_point"]))  # noqa: F405
            print("PLACE_WP      :", fmt6(PLACE_WAYPOINT_MM_DEG))  # noqa: F405
            print("PLACE_AP      :", fmt6(place_info["place_approach"]))  # noqa: F405
            print("PLACE_DN      :", fmt6(place_info["place_down"]))  # noqa: F405
            xy_target_mm = XY_LINEAR_STAGE_PLACE_POSITIONS_MM[idx] if ENABLE_XY_LINEAR_STAGE else None  # noqa: F405
            print("PLACE_BACK    :", fmt6(place_info["place_back"]))  # noqa: F405
            print("XY_TARGET_MM  :", xy_target_mm)
            print("XY_HOME_MM    :", XY_LINEAR_STAGE_HOME_MM if ENABLE_XY_LINEAR_STAGE else None)  # noqa: F405
            print("SAVED INFO    :", current_saved_info)

            cycle_result = {
                "index": idx + 1,
                "features": features,
                "saved_info": current_saved_info,
                "pick_info": pick_info,
                "place_info": place_info,
                "rl_place": None,
            }
            all_results.append(cycle_result)

            if DRY_RUN:  # noqa: F405
                if idx + 1 < TARGET_COUNT:  # noqa: F405
                    next_features, _, _, _, _, next_preview_img, next_saved_info = wait_for_valid_vision_result(  # noqa: F405
                        capture_idx=idx + 1,
                        visualize=False,
                    )
                    next_cycle_plan = build_cycle_plan_from_features(T_link0_cam, next_features, idx + 1)  # noqa: F405
                continue

            print(f"\n=== ITEM {idx + 1}: STEP 1 approach ===")
            node.move_l_and_wait(pick_info["approach_point"], speed=MOVE_SPEED, acceleration=MOVE_ACCEL, wait_start=WAIT_START_SEC)  # noqa: F405

            print(f"\n=== ITEM {idx + 1}: STEP 2 descend to pre-wobble ===")
            node.move_l_and_wait(pick_info["pre_wobble_point"], speed=GRIP_DESCENT_SPEED, acceleration=GRIP_DESCENT_ACCEL, wait_start=WAIT_START_SEC)  # noqa: F405

            print(f"\n=== ITEM {idx + 1}: STEP 3 wobble descent to pick ===")
            for wobble_idx, wobble_point in enumerate(pick_info["wobble_points"], start=1):
                print(f"--- wobble move {wobble_idx}/{len(pick_info['wobble_points'])} ---")
                node.move_l_and_wait(wobble_point, speed=WOBBLE_MOVE_SPEED, acceleration=WOBBLE_MOVE_ACCEL, wait_start=WAIT_START_SEC)  # noqa: F405

            print(f"\n=== ITEM {idx + 1}: STEP 4 gripper close ===")
            node.close_gripper()

            print(f"\n=== ITEM {idx + 1}: STEP 5 pick up ===")
            node.move_l_and_wait(pick_info["pick_up_point"], speed=MOVE_SPEED, acceleration=MOVE_ACCEL, wait_start=WAIT_START_SEC)  # noqa: F405

            if USE_RL_PLACE_DOWN:
                print(f"\n=== ITEM {idx + 1}: STEP 6-8 RL place motion from pick-up to selected target ===")
                start_world_pose = node.last_feedback_tcp_pos or pick_info["pick_up_point"]
                start_joint = node.last_feedback_jnt_ang
                place_target_world_pose, place_target_name = _select_rl_place_target(place_info)
                print("[RL PLACE] start world pose after pick-up :", fmt6(start_world_pose))  # noqa: F405
                print(f"[RL PLACE] target G2 world {place_target_name:>14}:", fmt6(place_target_world_pose))  # noqa: F405
                if start_joint is None:
                    raise RuntimeError("No joint feedback available after pick-up. Check MoveL feedback state.jnt_ang.")

                trajectory, rl_debug = rl_plan_joint_trajectory(
                    start_world_pose_mm_deg=start_world_pose,
                    start_joint_feedback=start_joint,
                    end_world_pose_mm_deg=place_target_world_pose,
                    model_path=RL_MODEL_PATH,
                    max_steps=RL_MAX_STEPS,
                )
                cycle_result["rl_place"] = rl_debug
                print("[RL PLACE] generated trajectory steps:", len(trajectory))
                print("[RL PLACE] debug:", json.dumps(rl_debug, indent=2, default=str))
                node.execute_rl_joint_trajectory(trajectory)

                if place_target_name == "place_approach":
                    print(f"\n=== ITEM {idx + 1}: STEP 8 final descend after RL approach ===")
                    node.move_l_and_wait(
                        place_info["place_down"],
                        speed=GRIP_DESCENT_SPEED,
                        acceleration=GRIP_DESCENT_ACCEL,
                        wait_start=WAIT_START_SEC,
                    )

                if idx + 1 < TARGET_COUNT:  # noqa: F405
                    prefetch_tag = f"ITEM {idx + 2}"
                    started = prefetcher.start(prefetch_tag, capture_idx=idx + 1)
                    if started:
                        print(f"[INFO] Started vision prefetch after RL place motion: {prefetch_tag}")
                    else:
                        print(f"[WARN] Vision prefetch already running, skip duplicate start: {prefetch_tag}")
            else:
                print(f"\n=== ITEM {idx + 1}: STEP 6 place waypoint ===")
                node.move_l_and_wait(PLACE_WAYPOINT_MM_DEG, speed=MOVE_SPEED, acceleration=MOVE_ACCEL, wait_start=WAIT_START_SEC)  # noqa: F405

                print(f"\n=== ITEM {idx + 1}: STEP 7 place approach ===")
                node.move_l_and_wait(place_info["place_approach"], speed=MOVE_SPEED, acceleration=MOVE_ACCEL, wait_start=WAIT_START_SEC)  # noqa: F405

                if idx + 1 < TARGET_COUNT:  # noqa: F405
                    prefetch_tag = f"ITEM {idx + 2}"
                    started = prefetcher.start(prefetch_tag, capture_idx=idx + 1)
                    if started:
                        print(f"[INFO] Started vision prefetch at place position for next cycle: {prefetch_tag}")
                    else:
                        print(f"[WARN] Vision prefetch already running, skip duplicate start: {prefetch_tag}")

                print(f"\n=== ITEM {idx + 1}: STEP 8 place down by MoveL fallback ===")
                node.move_l_and_wait(place_info["place_down"], speed=MOVE_SPEED, acceleration=MOVE_ACCEL, wait_start=WAIT_START_SEC)  # noqa: F405

            print(f"\n=== ITEM {idx + 1}: STEP 9 gripper open ===")
            node.open_gripper()

            print(f"\n=== ITEM {idx + 1}: STEP 10 place back only ===")
            node.move_l_and_wait(place_info["place_back"], speed=ESCAPE_MOVE_SPEED, acceleration=ESCAPE_MOVE_ACCEL, wait_start=WAIT_START_SEC)  # noqa: F405

            print(f"\n=== ITEM {idx + 1}: STEP 11 go via HOME before next pick ===")
            node.move_l_and_wait(HOME_POINT_MM_DEG, speed=MOVE_SPEED, acceleration=MOVE_ACCEL, wait_start=WAIT_START_SEC)  # noqa: F405

            if idx + 1 < TARGET_COUNT:  # noqa: F405
                print(f"\n=== PREPARE NEXT ITEM {idx + 2}: get prefetched vision result ===")
                prefetched = prefetcher.consume()
                if prefetched is None or prefetched[0] is None:
                    next_features, _, _, _, _, next_preview_img, next_saved_info = wait_for_valid_vision_result(  # noqa: F405
                        capture_idx=idx + 1,
                        visualize=False,
                    )
                else:
                    next_features, _, _, _, _, next_preview_img, next_saved_info = prefetched
                next_cycle_plan = build_cycle_plan_from_features(T_link0_cam, next_features, idx + 1)  # noqa: F405

        if not DRY_RUN:  # noqa: F405
            print("\n=== FINAL: HOME ===")
            node.move_l_and_wait(HOME_POINT_MM_DEG)  # noqa: F405

        with open(OUTPUT_PATH, "w", encoding="utf-8") as f:  # noqa: F405
            json.dump({"results": all_results}, f, indent=2)

        print(f"\nSaved: {OUTPUT_PATH}")  # noqa: F405
        print("\n=== DEMO7 PICK AND PLACE WITH RL PLACE COMPLETE ===")

    except Exception as exc:
        node.get_logger().error(str(exc))
    finally:
        try:
            if getattr(node, "plc", None) is not None:
                node.plc.close()
        except Exception:
            pass
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
