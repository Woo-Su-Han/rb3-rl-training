"""One-off: print MoveL [mm, deg] from joint angles [deg] for demo7_place_goals sync.

실기 예시 (2026): base 125°, shoulder -36.11°, elbow -57.34°, wrist1 -99.66°,
wrist2 -35.57°, wrist3 -122.13° → FK ``robot_fk_rb3`` link0 TCP.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as RSci

from rbpodo_rl.envs.robot_fk_rb3 import fk_full

PLACE_DOWN_Z_OFFSET_M = 0.110

if __name__ == "__main__":
    q_deg = np.array([125.0, -36.11, -57.34, -99.66, -35.57, -122.13], dtype=np.float64)
    q = np.radians(q_deg)
    T07, _, _, _ = fk_full(q)
    p_m = np.asarray(T07[:3, 3], dtype=np.float64).reshape(3)
    R = np.asarray(T07[:3, :3], dtype=np.float64)
    euler_deg = RSci.from_matrix(R).as_euler("xyz", degrees=True)
    mm = p_m * 1000.0
    down = np.concatenate([mm, euler_deg])
    approach = down.copy()
    approach[2] += PLACE_DOWN_Z_OFFSET_M * 1000.0
    print("place_down_mm_deg:", [round(float(x), 3) for x in down])
    print("approach_mm_deg: ", [round(float(x), 3) for x in approach])
