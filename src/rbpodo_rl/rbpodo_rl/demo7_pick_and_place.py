#!/usr/bin/env python3
import os
import json
import math
import sys
import time
import threading
import struct
from pymodbus.client import ModbusTcpClient
from typing import List, Dict, Any, Optional, Tuple

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CURRENT_DIR)
if PARENT_DIR not in sys.path:
    sys.path.append(PARENT_DIR)

import cv2
import numpy as np
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node

from rbpodo_msgs.action import MoveL
from rbpodo_msgs.srv import Eval

from Weatherstrip_3D_picking_point_from_camera_v2 import (
    init_realsense,
    get_aligned_frames,
    yolo_detection_from_frame,
    select_best_mask_v2,
    count_components_per_mask,
    get_selected_mask_info_v2,
    append_3d_features,
)

# ============================================================
# 파일 / ROS 설정
# ============================================================
HANDEYE_PATH = "/home/robotpc/calibration_ws/data/handeye_result.json"

SAVE_DIR = "/home/robotpc/calibration_ws/scripts/demo/data/demo5_pick_and_place"
OUTPUT_PATH = os.path.join(SAVE_DIR, "latest_demo7_pick_and_place_result.json")
os.makedirs(SAVE_DIR, exist_ok=True)

ROBOT_MOVE_L_ACTION = "/robot1/rbpodo_hardware/move_l"
GRIPPER_SERVICE = "/robot2/rbpodo_hardware/eval"

GRIPPER_CLOSE_SCRIPT = "set_box_dout(1,1)"
GRIPPER_OPEN_SCRIPT = "set_box_dout(1,0)"
GRIPPER_WAIT_SEC = 1.0

# ============================================================
# 실행 설정
# ============================================================
TARGET_COUNT = 9

VISUALIZE = True
DRY_RUN = False

MOVE_SPEED = 20.0
MOVE_ACCEL = 20.0
WAIT_START_SEC = 5.0

GRIP_DESCENT_SPEED = 8.0
GRIP_DESCENT_ACCEL = 8.0

# 마지막 관절이 왔다갔다하며 비집고 들어가는 구간 속도
WOBBLE_MOVE_SPEED = 10.0
WOBBLE_MOVE_ACCEL = 10.0

ESCAPE_MOVE_SPEED = 18.0
ESCAPE_MOVE_ACCEL = 18.0

# pick 관련
APPROACH_Z_OFFSET_M = 0.090
PICK_Z_BIAS_M = -0.019
PICK_LIFT_Z_OFFSET_M = 0.090

# Y축 보정
Y_PICK_BIAS_M = -0.016

# ============================================================
# 자세 관련
# ============================================================
BASE_RX_DEG = -180.0
BASE_RY_DEG = 0.0

USE_TILT_FROM_NORMAL = True

FLAT_RX_RAW_DEADBAND_DEG = 15.0
FLAT_RY_RAW_DEADBAND_DEG = 10.0

TILT_SCALE_RX = 0.12
TILT_SCALE_RY = 0.20

TILT_MAX_RX_DEG = 5.0
TILT_MAX_RY_DEG = 5.0

INVERT_RY_SIGN = True

# ============================================================
# yaw 관련
# ============================================================
TOOL_YAW_OFFSET_DEG = -90.0
USE_POSITIONAL_YAW_FINE_BIAS = True
YAW_FINE_AXIS = "y"
YAW_FINE_THRESHOLD_M = 0.0
YAW_FINE_BIAS_POS_DEG = 4.0
YAW_FINE_BIAS_NEG_DEG = -4.0

# ============================================================
# v2 비전 파라미터
# ============================================================
DEPTH_WINDOW_SIZE = 5
WINDOW_RADIUS = 7
NORMAL_SCALE = 40
LOCAL_NORMAL_PATCH_RADIUS = 7
LOCAL_NORMAL_MIN_POINTS = 20

# selection / filtering
CONFIDENCE_THRESHOLD = 0.50
TOPMOST_DEPTH_PERCENTILE = 50.0
MIN_VALID_DEPTH_M = 0.05
MAX_VALID_DEPTH_M = 2.00
CONF_SIMILARITY = 0.05
LONG_SIDE_SIMILARITY_PX = 20

# ============================================================
# 마스크 후처리: fragmented component merge
# ============================================================
MIN_COMPONENT_AREA_PX = 400
MERGE_X_GAP_PX = 90
MERGE_Y_CENTER_DIFF_PX = 45
MERGE_DEPTH_DIFF_M = 0.030
MERGE_ANGLE_DIFF_DEG = 18.0
MORPH_CLOSE_KERNEL = (31, 9)
FINAL_DILATE_KERNEL = (11, 5)

# ============================================================
# wobble 하강 관련
# ============================================================
ENABLE_WOBBLE_PICK = True
PRE_WOBBLE_Z_OFFSET_M = 0.030

WOBBLE_YAW_OFFSETS_DEG = [-5.0, 5.0, -3.5, 3.5, -2.0, 2.0, 0.0]
WOBBLE_Z_RATIOS = [0.88, 0.70, 0.52, 0.35, 0.20, 0.08, 0.00]

VISION_WAIT_POINT_MM_DEG = [0.0, 200.0, 300.0, -180.0, 0.0, 0.0]
HOME_POINT_MM_DEG = [-243.4, -5.92, 344.64, -180.00, 0.0, 89.96]

# ============================================================
# 플레이스 관련
# ============================================================
PLACE_WAYPOINT_MM_DEG = [-427.79, -5.78, 641.86, -110.00, 0.00, 89.96]

PLACE_APPROACH_POINTS_MM_DEG = [
    [299.83, -745.17, 467.81, -87.21, 2.97, -179.83],
    [299.83, -745.17, 467.81, -87.21, 2.97, -179.83],
    [299.83, -745.17, 467.81, -87.21, 2.97, -179.83],
    [299.83, -745.17, 467.81, -87.21, 2.97, -179.83],
    [299.83, -745.17, 467.81, -87.21, 2.97, -179.83],
    [299.83, -745.17, 467.81, -87.21, 2.97, -179.83],
    [299.83, -745.17, 467.81, -87.21, 2.97, -179.83],
    [299.83, -745.17, 467.81, -87.21, 2.97, -179.83],
    [299.83, -745.17, 467.81, -87.21, 2.97, -179.83],
]

PLACE_DOWN_Z_OFFSET_M = 0.110
PLACE_BACKOFF_Y_OFFSET_M = 0.150

# ============================================================
# PLC / XY 선형모터 설정
# ============================================================
PLC_IP = "192.168.1.101"
PLC_PORT = 502
UNIT_ID = 1

POS_SCALE = 100
VEL_SCALE = 100

ENABLE = 1 << 0
START_MOVE = 1 << 1
MODE_AUTO = 2

POLL_S = 0.05
ENABLE_XY_LINEAR_STAGE = True
XY_LINEAR_STAGE_VEL_MM_S = 30.0
XY_LINEAR_STAGE_HOME_MM = [0.0, 0.0]
XY_LINEAR_STAGE_PLACE_POSITIONS_MM = [
    [-100.0, -100.0],
    [-100.0, -100.0],
    [-100.0, -100.0],
    [-100.0, -100.0],
    [-100.0, -100.0],
    [-100.0, -100.0],
    [-100.0, -100.0],
    [-100.0, -100.0],
    [-100.0, -100.0],
]

# ============================================================
# 유틸
# ============================================================
def int32_to_regs_word_swap(value: int):
    packed = struct.pack(">i", int(value))
    hi, lo = struct.unpack(">HH", packed)
    return lo, hi


def fmt6(arr):
    return [round(float(v), 3) for v in arr]


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def wrap_deg(angle_deg: float) -> float:
    wrapped = (angle_deg + 180.0) % 360.0 - 180.0
    if abs(wrapped + 180.0) < 1e-9:
        return -180.0
    return wrapped


def normalize_vec(v):
    v = np.array(v, dtype=np.float64).reshape(3)
    n = np.linalg.norm(v)
    if n < 1e-9:
        raise RuntimeError(f"Vector norm too small: {v}")
    return v / n


def pose_mm_deg_to_m_rad(pose):
    pose = np.array(pose, dtype=np.float64)
    converted = pose.copy()
    converted[0:3] /= 1000.0
    converted[3:6] = np.radians(converted[3:6])
    return [float(v) for v in converted]


def transform_point(T_link0_cam, p_cam_xyz):
    p_cam_h = np.array([p_cam_xyz[0], p_cam_xyz[1], p_cam_xyz[2], 1.0], dtype=np.float64)
    p_robot_h = T_link0_cam @ p_cam_h
    return p_robot_h[:3]


def transform_vector(T_link0_cam, v_cam_xyz):
    R_link0_cam = np.array(T_link0_cam[:3, :3], dtype=np.float64)
    v_robot = R_link0_cam @ np.array(v_cam_xyz, dtype=np.float64).reshape(3)
    return v_robot


def resize_masks_to_color_shape(masks_np, color_img):
    h, w = color_img.shape[:2]

    if masks_np.ndim != 3 or len(masks_np) == 0:
        return np.empty((0, h, w), dtype=np.uint8)

    resized_masks = []
    for mask in masks_np:
        mask_u8 = (mask > 0).astype(np.uint8)
        mask_resized = cv2.resize(mask_u8, (w, h), interpolation=cv2.INTER_NEAREST)
        resized_masks.append(mask_resized.astype(np.uint8))

    return np.stack(resized_masks, axis=0)


def json_default_serializer(x):
    if hasattr(x, "tolist"):
        return x.tolist()
    if isinstance(x, (np.float32, np.float64, np.int32, np.int64)):
        return x.item()
    return str(x)


def print_feature_debug(features):
    print("\n================ FEATURES DEBUG ================")
    print("features keys:", features.keys())
    print(json.dumps(features, indent=2, ensure_ascii=False, default=json_default_serializer))
    print("================================================\n")


def get_mask_depth_stats(mask_u8: np.ndarray, depth_m: np.ndarray):
    vals = depth_m[mask_u8 > 0]
    vals = vals[np.isfinite(vals)]
    vals = vals[(vals >= MIN_VALID_DEPTH_M) & (vals <= MAX_VALID_DEPTH_M)]

    if vals.size == 0:
        return None

    median_z = float(np.percentile(vals, TOPMOST_DEPTH_PERCENTILE))
    min_z = float(np.min(vals))
    mean_z = float(np.mean(vals))
    valid_count = int(vals.size)
    area_px = int(np.count_nonzero(mask_u8 > 0))

    ys, xs = np.where(mask_u8 > 0)
    if len(xs) > 0 and len(ys) > 0:
        x0, x1 = int(np.min(xs)), int(np.max(xs))
        y0, y1 = int(np.min(ys)), int(np.max(ys))
        bbox_w = x1 - x0 + 1
        bbox_h = y1 - y0 + 1
        long_side_px = int(max(bbox_w, bbox_h))
    else:
        long_side_px = 0

    return {
        "median_z": median_z,
        "min_z": min_z,
        "mean_z": mean_z,
        "valid_count": valid_count,
        "area_px": area_px,
        "long_side_px": long_side_px,
    }


def angle_diff_deg(a, b):
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def compute_component_angle(mask_u8: np.ndarray) -> float:
    ys, xs = np.where(mask_u8 > 0)
    if len(xs) < 2:
        return 0.0
    pts = np.stack([xs.astype(np.float64), ys.astype(np.float64)], axis=1)
    mean = np.mean(pts, axis=0)
    pts_centered = pts - mean
    cov = np.cov(pts_centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    major = eigvecs[:, np.argmax(eigvals)]
    angle = math.degrees(math.atan2(float(major[1]), float(major[0])))
    angle = angle % 180.0
    return angle


def make_base_filename(idx: int):
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    return f"{timestamp}_image{idx + 1:02d}"


def save_capture_set(color_img, depth_m, preview_img, features, idx):
    base_name = make_base_filename(idx)

    rgb_path = os.path.join(SAVE_DIR, f"{base_name}.png")
    depth_npy_path = os.path.join(SAVE_DIR, f"{base_name}.npy")
    preview_path = os.path.join(SAVE_DIR, f"{base_name}_preview.png")

    cv2.imwrite(rgb_path, color_img)
    np.save(depth_npy_path, depth_m)

    if preview_img is not None:
        cv2.imwrite(preview_path, preview_img)
    else:
        preview_path = None

    saved = {
        "base_name": base_name,
        "rgb_path": rgb_path,
        "depth_npy_path": depth_npy_path,
        "preview_path": preview_path,
        "features": features,
    }

    print("\n=== CAPTURE SAVED ===")
    print("RGB PNG   :", rgb_path)
    print("Depth NPY :", depth_npy_path)
    print("Preview   :", preview_path)

    return saved


def extract_confidences_from_detection_meta(detection_meta):
    if detection_meta is None:
        return None

    try:
        if hasattr(detection_meta, "boxes") and detection_meta.boxes is not None:
            boxes = detection_meta.boxes
            if hasattr(boxes, "conf") and boxes.conf is not None:
                return np.asarray(boxes.conf.cpu().numpy(), dtype=np.float32).reshape(-1)

        if isinstance(detection_meta, (list, tuple)) and len(detection_meta) > 0:
            first = detection_meta[0]

            if hasattr(first, "boxes") and first.boxes is not None:
                boxes = first.boxes
                if hasattr(boxes, "conf") and boxes.conf is not None:
                    return np.asarray(boxes.conf.cpu().numpy(), dtype=np.float32).reshape(-1)

            if isinstance(first, dict):
                for key in ["conf", "confidence", "confidences", "scores"]:
                    if key in first:
                        return np.asarray(first[key], dtype=np.float32).reshape(-1)

        if isinstance(detection_meta, dict):
            for key in ["conf", "confidence", "confidences", "scores"]:
                if key in detection_meta:
                    return np.asarray(detection_meta[key], dtype=np.float32).reshape(-1)

    except Exception as e:
        print(f"[CONF FILTER] confidence parse failed: {e}")

    return None


def filter_masks_by_confidence(masks_np, detection_meta, threshold=CONFIDENCE_THRESHOLD):
    confidences = extract_confidences_from_detection_meta(detection_meta)

    if confidences is None:
        print("[CONF FILTER] confidence 정보 추출 실패 -> 필터 없이 진행")
        return masks_np, None

    if len(confidences) != len(masks_np):
        print(
            f"[CONF FILTER] confidence 개수 불일치: "
            f"len(confidences)={len(confidences)}, len(masks)={len(masks_np)} -> 필터 없이 진행"
        )
        return masks_np, confidences.tolist()

    keep_idx = [i for i, c in enumerate(confidences) if float(c) >= threshold]
    print(f"[CONF FILTER] raw confidences: {[round(float(c), 3) for c in confidences.tolist()]}")
    print(f"[CONF FILTER] keep idx (conf >= {threshold:.2f}): {keep_idx}")

    if len(keep_idx) == 0:
        return np.empty((0, masks_np.shape[1], masks_np.shape[2]), dtype=np.uint8), confidences.tolist()

    filtered_masks = masks_np[keep_idx]
    filtered_confs = [float(confidences[i]) for i in keep_idx]
    return filtered_masks, filtered_confs


# ============================================================
# component merge 후처리
# ============================================================
def get_component_infos(mask_u8: np.ndarray, depth_m: np.ndarray):
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    infos = []

    for label in range(1, num_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < MIN_COMPONENT_AREA_PX:
            continue

        x = int(stats[label, cv2.CC_STAT_LEFT])
        y = int(stats[label, cv2.CC_STAT_TOP])
        w = int(stats[label, cv2.CC_STAT_WIDTH])
        h = int(stats[label, cv2.CC_STAT_HEIGHT])

        comp_mask = (labels == label).astype(np.uint8)
        depth_stats = get_mask_depth_stats(comp_mask, depth_m)
        if depth_stats is None:
            continue

        cx = float(centroids[label][0])
        cy = float(centroids[label][1])
        angle = compute_component_angle(comp_mask)

        infos.append({
            "label": label,
            "mask": comp_mask,
            "area": area,
            "bbox": (x, y, w, h),
            "centroid": (cx, cy),
            "median_z": float(depth_stats["median_z"]),
            "angle_deg": float(angle),
        })

    return infos


def horizontal_gap_and_ydiff(info_a, info_b):
    ax, ay, aw, ah = info_a["bbox"]
    bx, by, bw, bh = info_b["bbox"]

    a_left, a_right = ax, ax + aw - 1
    b_left, b_right = bx, bx + bw - 1

    if a_right < b_left:
        x_gap = b_left - a_right
    elif b_right < a_left:
        x_gap = a_left - b_right
    else:
        x_gap = 0

    y_diff = abs(info_a["centroid"][1] - info_b["centroid"][1])
    return float(x_gap), float(y_diff)


def should_merge_components(info_a, info_b):
    x_gap, y_diff = horizontal_gap_and_ydiff(info_a, info_b)
    depth_diff = abs(info_a["median_z"] - info_b["median_z"])
    ang_diff = angle_diff_deg(info_a["angle_deg"], info_b["angle_deg"])

    merge = (
        x_gap <= MERGE_X_GAP_PX and
        y_diff <= MERGE_Y_CENTER_DIFF_PX and
        depth_diff <= MERGE_DEPTH_DIFF_M and
        ang_diff <= MERGE_ANGLE_DIFF_DEG
    )
    return merge, {
        "x_gap": x_gap,
        "y_diff": y_diff,
        "depth_diff": depth_diff,
        "ang_diff": ang_diff,
    }


def repair_single_mask_into_candidates(mask_idx: int, mask_u8: np.ndarray, depth_m: np.ndarray):
    comp_infos = get_component_infos(mask_u8, depth_m)
    repair_logs = []

    if len(comp_infos) == 0:
        repair_logs.append(f"[MASK REPAIR {mask_idx}] no valid components after area/depth filtering")
        return [], repair_logs

    repair_logs.append(f"[MASK REPAIR {mask_idx}] valid components: {len(comp_infos)}")

    parent = list(range(len(comp_infos)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(len(comp_infos)):
        for j in range(i + 1, len(comp_infos)):
            merge, dbg = should_merge_components(comp_infos[i], comp_infos[j])
            repair_logs.append(
                f"[MASK REPAIR {mask_idx}] comp {i}-{j}: "
                f"x_gap={dbg['x_gap']:.1f}, y_diff={dbg['y_diff']:.1f}, "
                f"depth_diff={dbg['depth_diff']:.4f}, ang_diff={dbg['ang_diff']:.1f} -> "
                f"{'MERGE' if merge else 'KEEP_SEPARATE'}"
            )
            if merge:
                union(i, j)

    groups: Dict[int, List[int]] = {}
    for i in range(len(comp_infos)):
        root = find(i)
        groups.setdefault(root, []).append(i)

    merged_masks = []
    for gid, comp_idx_list in groups.items():
        merged = np.zeros_like(mask_u8, dtype=np.uint8)
        for ci in comp_idx_list:
            merged = np.maximum(merged, comp_infos[ci]["mask"])

        merged = cv2.morphologyEx(
            merged,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, MORPH_CLOSE_KERNEL)
        )
        merged = cv2.dilate(
            merged,
            cv2.getStructuringElement(cv2.MORPH_RECT, FINAL_DILATE_KERNEL),
            iterations=1
        )
        merged = (merged > 0).astype(np.uint8)

        merged_masks.append(merged)
        repair_logs.append(
            f"[MASK REPAIR {mask_idx}] group {gid} -> merged components {comp_idx_list}, "
            f"area={int(np.count_nonzero(merged))}"
        )

    return merged_masks, repair_logs


def repair_fragmented_masks(masks_np: np.ndarray, depth_m: np.ndarray, confs: Optional[List[float]]):
    repaired_masks = []
    repaired_confs = []
    source_info = []
    all_logs = []

    for i, mask in enumerate(masks_np):
        conf = float(confs[i]) if confs is not None and i < len(confs) else None
        merged_list, logs = repair_single_mask_into_candidates(i, mask.astype(np.uint8), depth_m)
        all_logs.extend(logs)

        if len(merged_list) == 0:
            continue

        for merged_mask in merged_list:
            repaired_masks.append(merged_mask.astype(np.uint8))
            repaired_confs.append(conf if conf is not None else 1.0)
            source_info.append({
                "original_mask_idx": i,
                "conf": conf if conf is not None else 1.0,
            })

    if len(repaired_masks) == 0:
        h, w = masks_np.shape[1], masks_np.shape[2]
        repaired_masks_np = np.empty((0, h, w), dtype=np.uint8)
    else:
        repaired_masks_np = np.stack(repaired_masks, axis=0).astype(np.uint8)

    return repaired_masks_np, repaired_confs, source_info, all_logs


# ============================================================
# preview
# ============================================================
def draw_mask_outlines_only(base_img, masks_np, confs=None, selected_idx=None):
    preview = base_img.copy()

    if masks_np is None or len(masks_np) == 0:
        return preview

    for i, mask in enumerate(masks_np):
        mask_u8 = mask.astype(np.uint8)

        if selected_idx is not None and i == selected_idx:
            overlay = preview.copy()
            overlay[mask_u8 > 0] = (0, 255, 255)
            preview = cv2.addWeighted(overlay, 0.35, preview, 0.65, 0.0)

        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        color = (0, 0, 255) if selected_idx is not None and i == selected_idx else (255, 0, 0)
        thickness = 2 if selected_idx is not None and i == selected_idx else 1
        cv2.drawContours(preview, contours, -1, color, thickness)

        ys, xs = np.where(mask_u8 > 0)
        if len(xs) > 0 and len(ys) > 0:
            cx = int(np.mean(xs))
            cy = int(np.mean(ys))
            label = f"mask {i}"
            if confs is not None and i < len(confs):
                label += f" conf={confs[i]:.2f}"
            cv2.putText(
                preview,
                label,
                (cx, cy),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
                cv2.LINE_AA
            )

    return preview


def make_selection_preview(color_img, masks_np, selected_mask_idx, features, z_cam, confs=None, extra_text=None):
    preview = draw_mask_outlines_only(
        base_img=color_img,
        masks_np=masks_np,
        confs=confs,
        selected_idx=selected_mask_idx,
    )

    if features is not None and "skeleton_point_rc" in features:
        r = int(round(float(features["skeleton_point_rc"][0])))
        c = int(round(float(features["skeleton_point_rc"][1])))
        cv2.circle(preview, (c, r), 7, (255, 0, 0), -1)
        cv2.circle(preview, (c, r), 14, (255, 255, 255), 2)

    text_lines = [
        f"Selected mask idx: {selected_mask_idx}",
        f"Selected median z_cam: {z_cam:.4f} m",
        "Merged-mask candidate will be picked",
    ]
    if extra_text:
        text_lines.extend(extra_text)

    y0 = 35
    for i, line in enumerate(text_lines):
        y = y0 + i * 30
        cv2.putText(
            preview,
            line,
            (20, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 255, 255),
            2,
            cv2.LINE_AA
        )

    return preview


def make_no_pick_preview(color_img, masks_np, component_num, confs=None):
    preview = draw_mask_outlines_only(
        base_img=color_img,
        masks_np=masks_np,
        confs=confs,
        selected_idx=None,
    )

    if masks_np is not None and len(masks_np) > 0:
        for i, mask in enumerate(masks_np):
            ys, xs = np.where(mask > 0)
            if len(xs) > 0 and len(ys) > 0:
                cx = int(np.mean(xs))
                cy = int(np.mean(ys))
                parts = []
                if component_num is not None and i < len(component_num):
                    parts.append(f"comp={component_num[i]}")
                if parts:
                    cv2.putText(
                        preview,
                        " ".join(parts),
                        (cx, cy + 20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 255, 255),
                        2,
                        cv2.LINE_AA
                    )

    text_lines = [
        "No masks detected.",
        "YOLO masks exist, but candidate selection failed.",
        "Only conf >= 0.50 masks are shown.",
    ]

    y0 = 35
    for i, line in enumerate(text_lines):
        y = y0 + i * 32
        cv2.putText(
            preview,
            line,
            (20, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
            cv2.LINE_AA
        )

    return preview


def show_selection_preview_blocking(preview_img, item_idx: int, total_count: int):
    if preview_img is None:
        return
    window_name = f"Selected Weatherstrip for Pick ({item_idx}/{total_count})"
    cv2.imshow(window_name, preview_img)
    cv2.waitKey(0)
    try:
        cv2.destroyWindow(window_name)
    except Exception:
        pass


def show_no_pick_preview_blocking(preview_img):
    if preview_img is None:
        return
    window_name = "Vision Result (No Pick Candidate)"
    cv2.imshow(window_name, preview_img)
    cv2.waitKey(0)
    try:
        cv2.destroyWindow(window_name)
    except Exception:
        pass


# ============================================================
# PLC / XY 선형모터 제어
# ============================================================
class PLCController:
    def __init__(self, logger):
        self.logger = logger
        self.client = ModbusTcpClient(PLC_IP, port=PLC_PORT)
        self.lock = threading.Lock()
        self.seq = 1
        self.heartbeat = 0

    def connect(self):
        if not self.client.connect():
            self.logger.error("PLC connection failed")
            return False
        self.logger.info("PLC connected")
        return True

    def close(self):
        try:
            self.client.close()
        except Exception:
            pass

    def ensure_connection(self):
        try:
            connected = self.client.connected
        except Exception:
            connected = False

        if connected:
            return True

        self.logger.warning("PLC reconnect...")
        try:
            self.client.close()
        except Exception:
            pass

        time.sleep(0.2)
        ok = self.client.connect()
        if not ok:
            self.logger.error("PLC reconnect failed")
        return ok

    def read_regs_compat(self, addr, count):
        with self.lock:
            if not self.ensure_connection():
                return None

            try:
                rr = self.client.read_holding_registers(addr, count=count, slave=UNIT_ID)
            except TypeError:
                try:
                    rr = self.client.read_holding_registers(addr, count=count, device_id=UNIT_ID)
                except TypeError:
                    rr = self.client.read_holding_registers(addr, count)
            except Exception as e:
                self.logger.error(f"PLC read failed: {e}")
                return None

            return rr

    def write_block(self, block):
        with self.lock:
            if not self.ensure_connection():
                return False

            try:
                self.client.write_registers(0, block, slave=UNIT_ID)
                return True
            except TypeError:
                try:
                    self.client.write_registers(0, block, device_id=UNIT_ID)
                    return True
                except TypeError:
                    self.client.write_registers(0, block)
                    return True
            except Exception as e:
                self.logger.error(f"PLC write failed: {e}")
                return False

    def send_heartbeat(self):
        self.heartbeat = (self.heartbeat + 1) & 0xFFFF

    def enable_auto(self):
        self.send_heartbeat()

        block = [0] * 20
        block[0] = self.heartbeat
        block[1] = self.seq
        block[2] = ENABLE
        block[3] = MODE_AUTO

        ok = self.write_block(block)
        if ok:
            self.seq += 1
            self.logger.info("ENABLE + AUTO sent")
            time.sleep(0.5)
        return ok

    def move_xy(self, x_mm, y_mm, vel_mm_s):
        x_raw = int(x_mm * POS_SCALE)
        y_raw = int(y_mm * POS_SCALE)
        v_raw = int(vel_mm_s * VEL_SCALE)

        x_lo, x_hi = int32_to_regs_word_swap(x_raw)
        y_lo, y_hi = int32_to_regs_word_swap(y_raw)
        v_lo, v_hi = int32_to_regs_word_swap(v_raw)

        self.send_heartbeat()

        block = [0] * 20
        block[0] = self.heartbeat
        block[1] = self.seq
        block[2] = ENABLE | START_MOVE
        block[3] = MODE_AUTO
        block[4], block[5] = x_lo, x_hi
        block[6], block[7] = y_lo, y_hi
        block[8], block[9] = v_lo, v_hi
        block[10], block[11] = v_lo, v_hi

        if not self.write_block(block):
            return False

        self.seq += 1
        time.sleep(0.1)

        self.send_heartbeat()
        block[0] = self.heartbeat
        block[1] = self.seq
        block[2] = ENABLE

        if not self.write_block(block):
            return False

        self.seq += 1

        while True:
            rr = self.read_regs_compat(100, 20)
            if rr is None:
                time.sleep(POLL_S)
                continue

            try:
                regs = rr.registers
                flags = regs[2]
            except Exception:
                time.sleep(POLL_S)
                continue

            busy = bool(flags & (1 << 1))
            inpos = bool(flags & (1 << 2))

            if (not busy) and inpos:
                break

            time.sleep(POLL_S)

        self.logger.info(f"XY Motion Complete -> ({x_mm}, {y_mm})")
        return True


# ============================================================
# ROS Action / Service Client
# ============================================================
class RobotClient(Node):
    def __init__(self):
        super().__init__("demo7_pick_and_place")
        self._move_l_client = ActionClient(self, MoveL, ROBOT_MOVE_L_ACTION)
        self._grip_client = self.create_client(Eval, GRIPPER_SERVICE)

        self.plc = PLCController(self.get_logger()) if ENABLE_XY_LINEAR_STAGE else None

        self.last_feedback_tcp_pos = None
        self.last_feedback_jnt_ang = None

    def feedback_callback(self, feedback_msg):
        fb = feedback_msg.feedback
        if hasattr(fb, "state"):
            st = fb.state
            if hasattr(st, "tcp_pos"):
                self.last_feedback_tcp_pos = list(st.tcp_pos)
            if hasattr(st, "jnt_ang"):
                self.last_feedback_jnt_ang = list(st.jnt_ang)

    def move_l_and_wait(self, point_mm_deg, speed=MOVE_SPEED, acceleration=MOVE_ACCEL, wait_start=WAIT_START_SEC):
        self.get_logger().info(f"Waiting for action server: {ROBOT_MOVE_L_ACTION}")
        if not self._move_l_client.wait_for_server(timeout_sec=5.0):
            raise RuntimeError(f"Action server not available: {ROBOT_MOVE_L_ACTION}")

        goal_msg = MoveL.Goal()
        goal_msg.point = pose_mm_deg_to_m_rad(point_mm_deg)
        goal_msg.speed = float(speed)
        goal_msg.acceleration = float(acceleration)
        goal_msg.time_for_waiting_start = float(wait_start)

        print("\n====================================================")
        print("[SEND GOAL - MOVE_L]")
        print("Target point [mm, deg] =", fmt6(point_mm_deg))
        print("Goal point   [m, rad]  =", fmt6(goal_msg.point))
        print(f"speed={speed}, acceleration={acceleration}, wait_start={wait_start}")
        print("====================================================")

        send_goal_future = self._move_l_client.send_goal_async(
            goal_msg,
            feedback_callback=self.feedback_callback
        )
        rclpy.spin_until_future_complete(self, send_goal_future)

        goal_handle = send_goal_future.result()
        if goal_handle is None:
            raise RuntimeError("Failed to send move_l goal.")
        if not goal_handle.accepted:
            raise RuntimeError("move_l goal was rejected by server.")

        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)

        result_wrap = result_future.result()
        if result_wrap is None:
            raise RuntimeError("No result returned from move_l action.")

        return result_wrap.result

    def script_and_wait(self, script: str):
        self.get_logger().info(f"Waiting for gripper service: {GRIPPER_SERVICE}")
        if not self._grip_client.wait_for_service(timeout_sec=5.0):
            raise RuntimeError(f"Gripper service not available: {GRIPPER_SERVICE}")

        req = Eval.Request()
        req.script = script
        future = self._grip_client.call_async(req)
        rclpy.spin_until_future_complete(self, future)

        resp = future.result()
        if resp is None:
            raise RuntimeError(f"Script failed: {script}")

        self.get_logger().info(f"Executed: {script}")
        time.sleep(GRIPPER_WAIT_SEC)
        return resp

    def close_gripper(self):
        return self.script_and_wait(GRIPPER_CLOSE_SCRIPT)

    def open_gripper(self):
        return self.script_and_wait(GRIPPER_OPEN_SCRIPT)

    def connect_plc_and_enable_auto(self):
        if not ENABLE_XY_LINEAR_STAGE:
            return True
        if self.plc is None:
            raise RuntimeError("PLC controller is not initialized.")
        if not self.plc.connect():
            return False
        return self.plc.enable_auto()

    def move_xy_and_wait(self, x_mm: float, y_mm: float, vel_mm_s: float = XY_LINEAR_STAGE_VEL_MM_S):
        if not ENABLE_XY_LINEAR_STAGE:
            self.get_logger().info("XY linear stage disabled -> skip move")
            return True
        if self.plc is None:
            raise RuntimeError("PLC controller is not initialized.")
        self.get_logger().info(f"XY linear stage move -> x={x_mm:.3f} mm, y={y_mm:.3f} mm, vel={vel_mm_s:.3f} mm/s")
        ok = self.plc.move_xy(float(x_mm), float(y_mm), float(vel_mm_s))
        if not ok:
            raise RuntimeError(f"XY linear stage move failed: ({x_mm}, {y_mm})")
        return True


# ============================================================
# 비전 처리
# ============================================================
def evaluate_mask_candidate(mask_idx, mask_u8, depth_m, depth_intrin, component_count: int, conf_value: Optional[float], source_mask_idx: Optional[int] = None):
    stage_log = {
        "mask_idx": int(mask_idx),
        "source_mask_idx": int(source_mask_idx) if source_mask_idx is not None else None,
        "conf": float(conf_value) if conf_value is not None else None,
        "component_count": int(component_count),
        "depth_stats": "NOT_RUN",
        "select_best_mask_v2": "NOT_RUN",
        "get_selected_mask_info_v2": "NOT_RUN",
        "append_3d_features": "NOT_RUN",
        "skeleton_point_xyz": "NOT_RUN",
        "final": "FAIL",
        "fail_reason": "",
    }

    print(f"\n[CANDIDATE {mask_idx}] ====================================")
    print(
        f"[CANDIDATE {mask_idx}] source_mask_idx={stage_log['source_mask_idx']}, "
        f"conf={stage_log['conf']}, component_count={component_count}"
    )

    try:
        depth_stats = get_mask_depth_stats(mask_u8, depth_m)
        if depth_stats is None:
            stage_log["depth_stats"] = "FAIL"
            stage_log["fail_reason"] = "no valid depth in mask"
            print(f"[CANDIDATE {mask_idx}] depth_stats -> FAIL (no valid depth in mask)")
            return None, stage_log

        stage_log["depth_stats"] = "PASS"
        print(
            f"[CANDIDATE {mask_idx}] depth_stats -> PASS "
            f"(median_z={depth_stats['median_z']:.6f}, "
            f"min_z={depth_stats['min_z']:.6f}, "
            f"area_px={depth_stats['area_px']}, "
            f"long_side_px={depth_stats['long_side_px']})"
        )

        single_masks = np.expand_dims(mask_u8.astype(np.uint8), axis=0)

        selected_info = select_best_mask_v2(
            masks_np=single_masks,
            depth_m=depth_m
        )
        if selected_info is None:
            stage_log["select_best_mask_v2"] = "FAIL"
            stage_log["fail_reason"] = "select_best_mask_v2 returned None"
            print(f"[CANDIDATE {mask_idx}] select_best_mask_v2 -> FAIL")
            return None, stage_log

        stage_log["select_best_mask_v2"] = "PASS"
        print(f"[CANDIDATE {mask_idx}] select_best_mask_v2 -> PASS")

        features_2d = get_selected_mask_info_v2(
            selected_info=selected_info,
            window_radius=WINDOW_RADIUS,
            visualize=False,
            normal_scale=NORMAL_SCALE
        )
        if features_2d is None:
            stage_log["get_selected_mask_info_v2"] = "FAIL"
            stage_log["fail_reason"] = "get_selected_mask_info_v2 returned None"
            print(f"[CANDIDATE {mask_idx}] get_selected_mask_info_v2 -> FAIL")
            return None, stage_log

        stage_log["get_selected_mask_info_v2"] = "PASS"
        print(f"[CANDIDATE {mask_idx}] get_selected_mask_info_v2 -> PASS")

        features_all = append_3d_features(
            features=features_2d,
            depth_m=depth_m,
            depth_intrin=depth_intrin,
            selected_mask=selected_info["selected_mask"],
            window_size=DEPTH_WINDOW_SIZE,
            local_normal_patch_radius=LOCAL_NORMAL_PATCH_RADIUS,
            local_normal_min_points=LOCAL_NORMAL_MIN_POINTS
        )
        if features_all is None:
            stage_log["append_3d_features"] = "FAIL"
            stage_log["fail_reason"] = "append_3d_features returned None"
            print(f"[CANDIDATE {mask_idx}] append_3d_features -> FAIL")
            return None, stage_log

        stage_log["append_3d_features"] = "PASS"
        print(f"[CANDIDATE {mask_idx}] append_3d_features -> PASS")

        skeleton_xyz = features_all.get("skeleton_point_xyz", None)
        if skeleton_xyz is None:
            stage_log["skeleton_point_xyz"] = "FAIL"
            stage_log["fail_reason"] = "skeleton_point_xyz missing"
            print(f"[CANDIDATE {mask_idx}] skeleton_point_xyz -> FAIL")
            return None, stage_log

        stage_log["skeleton_point_xyz"] = "PASS"
        stage_log["final"] = "PASS"
        print(f"[CANDIDATE {mask_idx}] skeleton_point_xyz -> PASS (z={float(skeleton_xyz[2]):.6f})")
        print(f"[CANDIDATE {mask_idx}] FINAL -> PASS")

        candidate = {
            "mask_idx": int(mask_idx),
            "source_mask_idx": int(source_mask_idx) if source_mask_idx is not None else -1,
            "conf": float(conf_value) if conf_value is not None else 1.0,
            "median_z_cam": float(depth_stats["median_z"]),
            "min_z_cam": float(depth_stats["min_z"]),
            "mean_z_cam": float(depth_stats["mean_z"]),
            "area_px": int(depth_stats["area_px"]),
            "long_side_px": int(depth_stats["long_side_px"]),
            "component_count": int(component_count),
            "features": features_all,
        }
        return candidate, stage_log

    except Exception as e:
        stage_log["fail_reason"] = f"EXCEPTION: {e}"
        print(f"[CANDIDATE {mask_idx}] EXCEPTION -> {e}")
        return None, stage_log


def select_best_candidate(masks_np, depth_m, depth_intrin, component_num, confs, source_info):
    """
    Priority updated for DEMO6 based on professor feedback:
    1) confidence
    2) depth (smaller median_z_cam = closer / more top)
    3) long side length
    4) area
    """
    candidates = []
    candidate_logs = []

    for mask_idx, mask_u8 in enumerate(masks_np):
        comp_count = int(component_num[mask_idx]) if component_num is not None and mask_idx < len(component_num) else 1
        conf_value = float(confs[mask_idx]) if confs is not None and mask_idx < len(confs) else None
        src_idx = source_info[mask_idx]["original_mask_idx"] if source_info is not None and mask_idx < len(source_info) else None

        candidate, stage_log = evaluate_mask_candidate(
            mask_idx=mask_idx,
            mask_u8=mask_u8,
            depth_m=depth_m,
            depth_intrin=depth_intrin,
            component_count=comp_count,
            conf_value=conf_value,
            source_mask_idx=src_idx,
        )
        candidate_logs.append(stage_log)

        if candidate is not None:
            candidates.append(candidate)
            print(
                f"[BEST CANDIDATE] mask_idx={candidate['mask_idx']}, "
                f"src={candidate['source_mask_idx']}, "
                f"conf={candidate['conf']:.3f}, "
                f"long_side_px={candidate['long_side_px']}, "
                f"area_px={candidate['area_px']}, "
                f"median_z_cam={candidate['median_z_cam']:.6f}, "
                f"component_count={candidate['component_count']}"
            )

    print("\n================ CANDIDATE SUMMARY =================")
    for log in candidate_logs:
        print(
            f"mask_idx={log['mask_idx']} | "
            f"src={log['source_mask_idx']} | "
            f"conf={log['conf']} | "
            f"comp={log['component_count']} | "
            f"depth={log['depth_stats']} | "
            f"best_mask={log['select_best_mask_v2']} | "
            f"mask_info={log['get_selected_mask_info_v2']} | "
            f"append3d={log['append_3d_features']} | "
            f"skeleton={log['skeleton_point_xyz']} | "
            f"final={log['final']} | "
            f"reason={log['fail_reason']}"
        )
    print("===================================================\n")

    if not candidates:
        return None

    # DEMO6 priority:
    # 1) confidence
    # 2) depth (topmost / smaller z first)
    # 3) length
    # 4) area
    candidates.sort(
        key=lambda c: (
            -c["conf"],
            c["median_z_cam"],
            -c["long_side_px"],
            -c["area_px"],
        )
    )
    best = candidates[0]

    similar_conf_group = [
        c for c in candidates
        if abs(c["conf"] - best["conf"]) <= CONF_SIMILARITY
    ]
    if len(similar_conf_group) > 1:
        similar_conf_group.sort(
            key=lambda c: (
                -c["conf"],
                c["median_z_cam"],
                -c["long_side_px"],
                -c["area_px"],
            )
        )
        best = similar_conf_group[0]

        similar_len_group = [
            c for c in similar_conf_group
            if abs(c["long_side_px"] - best["long_side_px"]) <= LONG_SIDE_SIMILARITY_PX
        ]
        if len(similar_len_group) > 1:
            similar_len_group.sort(
                key=lambda c: (
                    c["median_z_cam"],
                    -c["conf"],
                    -c["long_side_px"],
                    -c["area_px"],
                )
            )
            best = similar_len_group[0]

    print(
        f"[BEST SELECTED] mask_idx={best['mask_idx']}, "
        f"src={best['source_mask_idx']}, "
        f"conf={best['conf']:.3f}, "
        f"long_side_px={best['long_side_px']}, "
        f"area_px={best['area_px']}, "
        f"median_z_cam={best['median_z_cam']:.6f}, "
        f"component_count={best['component_count']}"
    )
    return best


def capture_weatherstrip_result(capture_idx, visualize=False):
    pipeline, align, depth_scale = init_realsense()

    try:
        for _ in range(10):
            color_img, depth_m, depth_intrin = get_aligned_frames(pipeline, align, depth_scale)
            if color_img is None:
                continue

        color_img, depth_m, depth_intrin = get_aligned_frames(pipeline, align, depth_scale)
        if color_img is None:
            print("No masks detected.")
            if visualize:
                preview = np.zeros((720, 1280, 3), dtype=np.uint8)
                cv2.putText(
                    preview,
                    "No masks detected.",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA
                )
                show_no_pick_preview_blocking(preview)
            return None, None, None, None, None, None, None

        masks_np, annot, detection_meta = yolo_detection_from_frame(color_img)
        print(f"raw masks shape: {masks_np.shape}")
        print(f"dtype: {masks_np.dtype}")

        masks_np = resize_masks_to_color_shape(masks_np, color_img)
        print(f"resized masks shape: {masks_np.shape}")

        masks_np, kept_confs = filter_masks_by_confidence(
            masks_np=masks_np,
            detection_meta=detection_meta,
            threshold=CONFIDENCE_THRESHOLD,
        )

        print(f"filtered masks shape (conf >= {CONFIDENCE_THRESHOLD:.2f}): {masks_np.shape}")

        if masks_np.ndim != 3 or len(masks_np) == 0:
            print("No masks detected.")
            if visualize:
                preview = color_img.copy()
                cv2.putText(
                    preview,
                    f"No masks detected. (all conf < {CONFIDENCE_THRESHOLD:.2f})",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA
                )
                show_no_pick_preview_blocking(preview)
            return None, color_img, depth_m, depth_intrin, annot, None, None

        repaired_masks_np, repaired_confs, source_info, repair_logs = repair_fragmented_masks(
            masks_np=masks_np,
            depth_m=depth_m,
            confs=kept_confs,
        )

        print("\n================ MASK REPAIR LOG =================")
        for line in repair_logs:
            print(line)
        print("==================================================\n")

        print(f"repaired masks shape: {repaired_masks_np.shape}")

        if repaired_masks_np.ndim != 3 or len(repaired_masks_np) == 0:
            print("No masks detected.")
            if visualize:
                preview = color_img.copy()
                cv2.putText(
                    preview,
                    "No masks detected. (repair produced no valid masks)",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA
                )
                show_no_pick_preview_blocking(preview)
            return None, color_img, depth_m, depth_intrin, annot, None, None

        component_num = count_components_per_mask(repaired_masks_np)
        print("component_num after repair:", component_num)

        best_candidate = select_best_candidate(
            masks_np=repaired_masks_np,
            depth_m=depth_m,
            depth_intrin=depth_intrin,
            component_num=component_num,
            confs=repaired_confs,
            source_info=source_info,
        )

        if best_candidate is None:
            print("No masks detected.")
            no_pick_preview = make_no_pick_preview(
                color_img=color_img,
                masks_np=repaired_masks_np,
                component_num=component_num,
                confs=repaired_confs,
            )
            if visualize:
                show_no_pick_preview_blocking(no_pick_preview)
            return None, color_img, depth_m, depth_intrin, annot, no_pick_preview, None

        features_all = best_candidate["features"]
        selected_mask_idx = best_candidate["mask_idx"]
        selected_z_cam = best_candidate["median_z_cam"]

        print_feature_debug(features_all)

        extra_text = [
            f"src_mask_idx: {best_candidate['source_mask_idx']}",
            f"conf: {best_candidate['conf']:.2f}",
            f"long_side_px: {best_candidate['long_side_px']}",
            f"area_px: {best_candidate['area_px']}",
            f"min_z_cam: {best_candidate['min_z_cam']:.4f} m",
            f"component_count: {best_candidate['component_count']}",
        ]

        preview_img = make_selection_preview(
            color_img=color_img,
            masks_np=repaired_masks_np,
            selected_mask_idx=selected_mask_idx,
            features=features_all,
            z_cam=selected_z_cam,
            confs=repaired_confs,
            extra_text=extra_text,
        )

        if visualize:
            cv2.imshow("Selected Weatherstrip for Pick", preview_img)
            cv2.waitKey(0)
            try:
                cv2.destroyWindow("Selected Weatherstrip for Pick")
            except Exception:
                pass

        saved_info = save_capture_set(
            color_img=color_img,
            depth_m=depth_m,
            preview_img=preview_img,
            features=features_all,
            idx=capture_idx,
        )

        return features_all, color_img, depth_m, depth_intrin, annot, preview_img, saved_info

    finally:
        pipeline.stop()


def wait_for_valid_vision_result(capture_idx, visualize=False):
    while True:
        result = capture_weatherstrip_result(capture_idx=capture_idx, visualize=visualize)
        features = result[0]
        if features is not None:
            return result
        time.sleep(0.2)


# ============================================================
# 자세 계산
# ============================================================
def compute_arrow_based_yaw_deg(features, picking_robot_m):
    tangent_rc = np.array(features["tangent_rc"], dtype=np.float64)
    tx, ty = float(tangent_rc[0]), float(tangent_rc[1])

    if math.hypot(tx, ty) < 1e-9:
        raise RuntimeError("tangent_rc vector is too small.")

    yaw_tangent_deg = math.degrees(math.atan2(ty, tx))
    base_yaw_deg = wrap_deg(yaw_tangent_deg + TOOL_YAW_OFFSET_DEG)

    if USE_POSITIONAL_YAW_FINE_BIAS:
        axis_value = float(picking_robot_m[1]) if YAW_FINE_AXIS == "y" else float(picking_robot_m[0])
        fine_bias_deg = YAW_FINE_BIAS_POS_DEG if axis_value >= YAW_FINE_THRESHOLD_M else YAW_FINE_BIAS_NEG_DEG
    else:
        fine_bias_deg = 0.0

    grasp_yaw_deg = wrap_deg(base_yaw_deg + fine_bias_deg)

    debug = {
        "skeleton_point_rc": [float(features["skeleton_point_rc"][0]), float(features["skeleton_point_rc"][1])],
        "tangent_rc": [float(tx), float(ty)],
        "yaw_tangent_deg": float(yaw_tangent_deg),
        "base_yaw_deg": float(base_yaw_deg),
        "fine_bias_deg": float(fine_bias_deg),
        "grasp_yaw_deg": float(grasp_yaw_deg),
    }
    return grasp_yaw_deg, debug


def compute_limited_tilt_angles(T_link0_cam, features, picking_robot_m):
    yaw_deg, yaw_debug = compute_arrow_based_yaw_deg(features, picking_robot_m)

    if not USE_TILT_FROM_NORMAL:
        return BASE_RX_DEG, BASE_RY_DEG, yaw_deg, {
            "pose_mode": "no_tilt",
            "yaw_debug": yaw_debug,
        }

    normal_cam = features.get("normal_3d_vector", None)
    if normal_cam is None:
        return BASE_RX_DEG, BASE_RY_DEG, yaw_deg, {
            "pose_mode": "no_normal",
            "yaw_debug": yaw_debug,
        }

    normal_cam = normalize_vec(normal_cam)
    normal_robot = normalize_vec(transform_vector(T_link0_cam, normal_cam))

    if normal_robot[2] > 0.0:
        normal_robot = -normal_robot

    nx, ny, nz = [float(v) for v in normal_robot]

    tilt_rx_raw_deg = math.degrees(math.atan2(ny, -nz))
    tilt_ry_raw_deg = -math.degrees(math.atan2(nx, -nz))

    if abs(tilt_rx_raw_deg) <= FLAT_RX_RAW_DEADBAND_DEG:
        tilt_rx_deg = 0.0
        rx_mode = "flat_deadband"
    else:
        residual_rx = math.copysign(
            abs(tilt_rx_raw_deg) - FLAT_RX_RAW_DEADBAND_DEG,
            tilt_rx_raw_deg
        )
        tilt_rx_deg = residual_rx * TILT_SCALE_RX
        tilt_rx_deg = clamp(tilt_rx_deg, -TILT_MAX_RX_DEG, TILT_MAX_RX_DEG)
        rx_mode = "tilt_applied"

    if abs(tilt_ry_raw_deg) <= FLAT_RY_RAW_DEADBAND_DEG:
        tilt_ry_deg = 0.0
        ry_mode = "flat_deadband"
    else:
        residual_ry = math.copysign(
            abs(tilt_ry_raw_deg) - FLAT_RY_RAW_DEADBAND_DEG,
            tilt_ry_raw_deg
        )
        if INVERT_RY_SIGN:
            tilt_ry_deg = -residual_ry * TILT_SCALE_RY
        else:
            tilt_ry_deg = residual_ry * TILT_SCALE_RY
        tilt_ry_deg = clamp(tilt_ry_deg, -TILT_MAX_RY_DEG, TILT_MAX_RY_DEG)
        ry_mode = "tilt_applied"

    rx_deg = BASE_RX_DEG + tilt_rx_deg
    ry_deg = BASE_RY_DEG + tilt_ry_deg
    rz_deg = yaw_deg

    debug = {
        "pose_mode": "limited_tilt",
        "yaw_debug": yaw_debug,
        "normal_cam": [float(v) for v in normal_cam],
        "normal_robot": [float(v) for v in normal_robot],
        "tilt_rx_raw_deg": float(tilt_rx_raw_deg),
        "tilt_ry_raw_deg": float(tilt_ry_raw_deg),
        "tilt_rx_deg": float(tilt_rx_deg),
        "tilt_ry_deg": float(tilt_ry_deg),
        "rx_mode": rx_mode,
        "ry_mode": ry_mode,
        "rx_deg": float(rx_deg),
        "ry_deg": float(ry_deg),
        "rz_deg": float(rz_deg),
    }
    return rx_deg, ry_deg, rz_deg, debug


# ============================================================
# 비전 프리패치
# ============================================================
class VisionPrefetcher:
    def __init__(self):
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._result = None
        self._error = None
        self._running = False
        self._tag = None

    def start(self, tag: str, capture_idx: int):
        with self._lock:
            if self._running:
                print(f"[VISION PREFETCH] already running: {self._tag}")
                return False

            self._running = True
            self._result = None
            self._error = None
            self._tag = tag

            def worker():
                try:
                    print(f"[VISION PREFETCH] start: {tag}")
                    result = capture_weatherstrip_result(capture_idx=capture_idx, visualize=False)
                    with self._lock:
                        self._result = result
                        print(f"[VISION PREFETCH] done: {tag}")
                except Exception as e:
                    with self._lock:
                        self._error = e
                        print(f"[VISION PREFETCH] failed: {tag} / {e}")
                finally:
                    with self._lock:
                        self._running = False

            self._thread = threading.Thread(target=worker, daemon=True)
            self._thread.start()
            return True

    def consume(self):
        thread_to_join = None
        with self._lock:
            thread_to_join = self._thread

        if thread_to_join is not None:
            thread_to_join.join()

        with self._lock:
            if self._error is not None:
                err = self._error
                self._error = None
                self._result = None
                self._thread = None
                self._tag = None
                raise err

            result = self._result
            self._result = None
            self._thread = None
            self._tag = None
            return result


# ============================================================
# 포즈 생성
# ============================================================
def build_wobble_descent_points(pre_wobble_point, pick_point):
    if len(WOBBLE_YAW_OFFSETS_DEG) != len(WOBBLE_Z_RATIOS):
        raise RuntimeError("WOBBLE_YAW_OFFSETS_DEG and WOBBLE_Z_RATIOS length mismatch.")

    px, py, pz, prx, pry, pyaw = [float(v) for v in pick_point]
    _, _, pz_pre, _, _, _ = [float(v) for v in pre_wobble_point]

    wobble_points = []
    for yaw_offset_deg, z_ratio in zip(WOBBLE_YAW_OFFSETS_DEG, WOBBLE_Z_RATIOS):
        z_mm = pz + (pz_pre - pz) * float(z_ratio)
        point = [
            float(px),
            float(py),
            float(z_mm),
            float(prx),
            float(pry),
            float(wrap_deg(pyaw + yaw_offset_deg)),
        ]
        wobble_points.append(point)

    wobble_points[-1] = [
        float(pick_point[0]),
        float(pick_point[1]),
        float(pick_point[2]),
        float(pick_point[3]),
        float(pick_point[4]),
        float(pick_point[5]),
    ]
    return wobble_points


def build_pick_points(T_link0_cam, features):
    picking_cam = features.get("skeleton_point_xyz", None)
    if picking_cam is None:
        raise RuntimeError("skeleton_point_xyz is missing.")

    picking_robot_m = transform_point(T_link0_cam, picking_cam)
    picking_robot_m[1] += Y_PICK_BIAS_M

    grasp_rx_deg, grasp_ry_deg, grasp_yaw_deg, pose_debug = compute_limited_tilt_angles(
        T_link0_cam=T_link0_cam,
        features=features,
        picking_robot_m=picking_robot_m
    )

    pick_robot_m = picking_robot_m.copy()
    pick_robot_m[2] += PICK_Z_BIAS_M

    approach_robot_m = pick_robot_m.copy()
    approach_robot_m[2] += APPROACH_Z_OFFSET_M
    approach_robot_m[2] = min(approach_robot_m[2], 0.35)

    pre_wobble_robot_m = pick_robot_m.copy()
    pre_wobble_robot_m[2] += PRE_WOBBLE_Z_OFFSET_M
    pre_wobble_robot_m[2] = min(pre_wobble_robot_m[2], approach_robot_m[2])

    pick_up_robot_m = pick_robot_m.copy()
    pick_up_robot_m[2] += PICK_LIFT_Z_OFFSET_M

    approach_point = [
        float(approach_robot_m[0] * 1000.0),
        float(approach_robot_m[1] * 1000.0),
        float(approach_robot_m[2] * 1000.0),
        float(grasp_rx_deg),
        float(grasp_ry_deg),
        float(grasp_yaw_deg),
    ]

    pre_wobble_point = [
        float(pre_wobble_robot_m[0] * 1000.0),
        float(pre_wobble_robot_m[1] * 1000.0),
        float(pre_wobble_robot_m[2] * 1000.0),
        float(grasp_rx_deg),
        float(grasp_ry_deg),
        float(grasp_yaw_deg),
    ]

    pick_point = [
        float(pick_robot_m[0] * 1000.0),
        float(pick_robot_m[1] * 1000.0),
        float(pick_robot_m[2] * 1000.0),
        float(grasp_rx_deg),
        float(grasp_ry_deg),
        float(grasp_yaw_deg),
    ]

    pick_up_point = [
        float(pick_up_robot_m[0] * 1000.0),
        float(pick_up_robot_m[1] * 1000.0),
        float(pick_up_robot_m[2] * 1000.0),
        float(grasp_rx_deg),
        float(grasp_ry_deg),
        float(grasp_yaw_deg),
    ]

    wobble_points = build_wobble_descent_points(pre_wobble_point, pick_point) if ENABLE_WOBBLE_PICK else [pick_point]

    return {
        "approach_point": approach_point,
        "pre_wobble_point": pre_wobble_point,
        "pick_point": pick_point,
        "pick_up_point": pick_up_point,
        "wobble_points": wobble_points,
        "picking_robot_m": picking_robot_m.tolist(),
        "grasp_rx_deg": grasp_rx_deg,
        "grasp_ry_deg": grasp_ry_deg,
        "grasp_yaw_deg": grasp_yaw_deg,
        "pose_debug": pose_debug,
    }


def build_place_points(place_approach_point_mm_deg):
    place_approach = list(place_approach_point_mm_deg)

    place_down = list(place_approach_point_mm_deg)
    place_down[2] -= PLACE_DOWN_Z_OFFSET_M * 1000.0

    place_back = list(place_down)
    place_back[1] += PLACE_BACKOFF_Y_OFFSET_M * 1000.0

    return {
        "place_approach": place_approach,
        "place_down": place_down,
        "place_back": place_back,
    }


def build_cycle_plan_from_features(T_link0_cam, features, item_idx_zero_based: int):
    if item_idx_zero_based >= len(PLACE_APPROACH_POINTS_MM_DEG):
        raise RuntimeError(f"PLACE_APPROACH_POINTS_MM_DEG index out of range: {item_idx_zero_based}")

    pick_info = build_pick_points(T_link0_cam, features)
    place_info = build_place_points(PLACE_APPROACH_POINTS_MM_DEG[item_idx_zero_based])

    return {
        "features": features,
        "pick_info": pick_info,
        "place_info": place_info,
    }


# ============================================================
# 메인
# ============================================================
def main():
    with open(HANDEYE_PATH, "r", encoding="utf-8") as f:
        handeye = json.load(f)
    T_link0_cam = np.array(handeye["T_link0_cam"], dtype=np.float64)

    if len(PLACE_APPROACH_POINTS_MM_DEG) < TARGET_COUNT:
        print("[ERROR] PLACE_APPROACH_POINTS_MM_DEG 개수가 TARGET_COUNT보다 적어.")
        sys.exit(1)

    if ENABLE_XY_LINEAR_STAGE and len(XY_LINEAR_STAGE_PLACE_POSITIONS_MM) < TARGET_COUNT:
        print("[ERROR] XY_LINEAR_STAGE_PLACE_POSITIONS_MM 개수가 TARGET_COUNT보다 적어.")
        sys.exit(1)

    rclpy.init()
    node = RobotClient()
    prefetcher = VisionPrefetcher()

    all_results: List[Dict[str, Any]] = []

    try:
        if not DRY_RUN and ENABLE_XY_LINEAR_STAGE:
            print("\n=== PLC / XY LINEAR STAGE INIT ===")
            if not node.connect_plc_and_enable_auto():
                raise RuntimeError("Failed to initialize PLC / XY linear stage")

        if not DRY_RUN:
            print("\n=== Move to VISION_WAIT (FIRST ONLY) ===")
            node.move_l_and_wait(VISION_WAIT_POINT_MM_DEG)

        print("\n=== INITIAL VISION (ITEM 1) ===")
        features, color_img, depth_m, depth_intrin, annot, preview_img, saved_info = wait_for_valid_vision_result(
            capture_idx=0,
            visualize=False
        )
        next_cycle_plan = build_cycle_plan_from_features(T_link0_cam, features, 0)
        next_preview_img = preview_img
        next_saved_info = saved_info

        for idx in range(TARGET_COUNT):
            print(f"\n================ ITEM {idx + 1} / {TARGET_COUNT} ================\n")

            current_cycle_plan = next_cycle_plan
            current_preview_img = next_preview_img
            current_saved_info = next_saved_info

            if VISUALIZE:
                show_selection_preview_blocking(current_preview_img, idx + 1, TARGET_COUNT)

            features = current_cycle_plan["features"]
            pick_info = current_cycle_plan["pick_info"]
            place_info = current_cycle_plan["place_info"]

            print(f"=== ITEM {idx + 1}: vision features ===")
            print(features)

            print(f"=== ITEM {idx + 1}: Planned points ===")
            print("APPROACH      :", fmt6(pick_info["approach_point"]))
            print("PRE_WOBBLE    :", fmt6(pick_info["pre_wobble_point"]))
            print("PICK          :", fmt6(pick_info["pick_point"]))
            print("PICK_UP       :", fmt6(pick_info["pick_up_point"]))
            print("PLACE_WP      :", fmt6(PLACE_WAYPOINT_MM_DEG))
            print("PLACE_AP      :", fmt6(place_info["place_approach"]))
            print("PLACE_DN      :", fmt6(place_info["place_down"]))
            xy_target_mm = XY_LINEAR_STAGE_PLACE_POSITIONS_MM[idx] if ENABLE_XY_LINEAR_STAGE else None
            print("PLACE_BACK    :", fmt6(place_info["place_back"]))
            print("XY_TARGET_MM  :", xy_target_mm)
            print("XY_HOME_MM    :", XY_LINEAR_STAGE_HOME_MM if ENABLE_XY_LINEAR_STAGE else None)
            print("POSE DEBUG    :", pick_info["pose_debug"])
            print("HOME_WP       :", fmt6(HOME_POINT_MM_DEG))
            print("SAVED INFO    :", current_saved_info)

            cycle_result = {
                "index": idx + 1,
                "features": features,
                "saved_info": current_saved_info,
                "pick_info": pick_info,
                "place_info": place_info,
            }
            all_results.append(cycle_result)

            if DRY_RUN:
                if idx + 1 < TARGET_COUNT:
                    next_features, _, _, _, _, next_preview_img, next_saved_info = wait_for_valid_vision_result(
                        capture_idx=idx + 1,
                        visualize=False
                    )
                    next_cycle_plan = build_cycle_plan_from_features(T_link0_cam, next_features, idx + 1)
                continue

            print(f"\n=== ITEM {idx + 1}: STEP 1 approach ===")
            node.move_l_and_wait(
                pick_info["approach_point"],
                speed=MOVE_SPEED,
                acceleration=MOVE_ACCEL,
                wait_start=WAIT_START_SEC
            )

            print(f"\n=== ITEM {idx + 1}: STEP 2 descend to pre-wobble ===")
            node.move_l_and_wait(
                pick_info["pre_wobble_point"],
                speed=GRIP_DESCENT_SPEED,
                acceleration=GRIP_DESCENT_ACCEL,
                wait_start=WAIT_START_SEC
            )

            print(f"\n=== ITEM {idx + 1}: STEP 3 wobble descent to pick ===")
            for wobble_idx, wobble_point in enumerate(pick_info["wobble_points"], start=1):
                print(f"--- wobble move {wobble_idx}/{len(pick_info['wobble_points'])} ---")
                node.move_l_and_wait(
                    wobble_point,
                    speed=WOBBLE_MOVE_SPEED,
                    acceleration=WOBBLE_MOVE_ACCEL,
                    wait_start=WAIT_START_SEC
                )

            print(f"\n=== ITEM {idx + 1}: STEP 4 gripper close ===")
            node.close_gripper()

            print(f"\n=== ITEM {idx + 1}: STEP 5 pick up ===")
            node.move_l_and_wait(
                pick_info["pick_up_point"],
                speed=MOVE_SPEED,
                acceleration=MOVE_ACCEL,
                wait_start=WAIT_START_SEC
            )

            print(f"\n=== ITEM {idx + 1}: STEP 6 place waypoint ===")
            node.move_l_and_wait(
                PLACE_WAYPOINT_MM_DEG,
                speed=MOVE_SPEED,
                acceleration=MOVE_ACCEL,
                wait_start=WAIT_START_SEC
            )

            print(f"\n=== ITEM {idx + 1}: STEP 7 place approach ===")
            node.move_l_and_wait(
                place_info["place_approach"],
                speed=MOVE_SPEED,
                acceleration=MOVE_ACCEL,
                wait_start=WAIT_START_SEC
            )

            if idx + 1 < TARGET_COUNT:
                prefetch_tag = f"ITEM {idx + 2}"
                started = prefetcher.start(prefetch_tag, capture_idx=idx + 1)
                if started:
                    print(f"[INFO] Started vision prefetch at place position for next cycle: {prefetch_tag}")
                else:
                    print(f"[WARN] Vision prefetch already running, skip duplicate start: {prefetch_tag}")

            print(f"\n=== ITEM {idx + 1}: STEP 8 place down ===")
            node.move_l_and_wait(
                place_info["place_down"],
                speed=MOVE_SPEED,
                acceleration=MOVE_ACCEL,
                wait_start=WAIT_START_SEC
            )

            print(f"\n=== ITEM {idx + 1}: STEP 9 gripper open ===")
            node.open_gripper()

            print(f"\n=== ITEM {idx + 1}: STEP 10 place back only ===")
            node.move_l_and_wait(
                place_info["place_back"],
                speed=ESCAPE_MOVE_SPEED,
                acceleration=ESCAPE_MOVE_ACCEL,
                wait_start=WAIT_START_SEC
            )

            print(f"\n=== ITEM {idx + 1}: STEP 11 go via HOME before next pick ===")
            node.move_l_and_wait(
                HOME_POINT_MM_DEG,
                speed=MOVE_SPEED,
                acceleration=MOVE_ACCEL,
                wait_start=WAIT_START_SEC
            )

            if idx + 1 < TARGET_COUNT:
                print(f"\n=== PREPARE NEXT ITEM {idx + 2}: get prefetched vision result ===")
                prefetched = prefetcher.consume()

                if prefetched is None or prefetched[0] is None:
                    next_features, _, _, _, _, next_preview_img, next_saved_info = wait_for_valid_vision_result(
                        capture_idx=idx + 1,
                        visualize=False
                    )
                else:
                    next_features, _, _, _, _, next_preview_img, next_saved_info = prefetched

                next_cycle_plan = build_cycle_plan_from_features(T_link0_cam, next_features, idx + 1)

        if not DRY_RUN:
            print("\n=== FINAL: HOME ===")
            node.move_l_and_wait(HOME_POINT_MM_DEG)

        with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
            json.dump({"results": all_results}, f, indent=2)

        print(f"\nSaved: {OUTPUT_PATH}")
        print("\n=== DEMO5 PICK AND PLACE COMPLETE ===")

    except Exception as e:
        node.get_logger().error(str(e))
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
