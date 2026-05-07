#!/usr/bin/env python3
"""
TensorBoard tfevents에서 rollout/ep_rew_mean, rollout/ep_len_mean 추출 후 비교 그래프 생성.
Usage:
  python scripts/compare_runs.py
  python scripts/compare_runs.py --before runs/sac_P_seed1688812996_20260313_004702 --after runs/sac_P_seed1714358746_20260313_075248
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# tensorboard events 읽기
try:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
except ImportError:
    print("tensorboard 필요: pip install tensorboard")
    raise


def find_tb_dir(run_path: str) -> str | None:
    """run 폴더 내 tb 하위 디렉토리 찾기."""
    p = Path(run_path)
    tb = p / "tb"
    if not tb.exists():
        return None
    for sub in tb.iterdir():
        if sub.is_dir():
            return str(sub)
    return None


def load_scalar(run_path: str, tag: str) -> tuple[np.ndarray, np.ndarray]:
    """tfevents에서 scalar 시계열 (step, value) 반환."""
    tb_dir = find_tb_dir(run_path)
    if tb_dir is None:
        raise FileNotFoundError(f"tb 없음: {run_path}")
    # scalars=0: 제한 없이 전체 로드 (기본값이면 1k~2k개만 로드됨)
    acc = EventAccumulator(tb_dir, size_guidance={"scalars": 0})
    acc.Reload()
    if tag not in acc.Tags().get("scalars", []):
        return np.array([]), np.array([])
    events = acc.Scalars(tag)
    steps = np.array([e.step for e in events])
    vals = np.array([e.value for e in events])
    return steps, vals


def smooth(y: np.ndarray, window: int = 5) -> np.ndarray:
    if len(y) < window:
        return y
    return np.convolve(y, np.ones(window) / window, mode="valid")


def main():
    parser = argparse.ArgumentParser(description="바닥 충돌 전/후 학습 비교 그래프")
    parser.add_argument("--before", type=str, default=None, help="바닥 충돌 추가 전 run 경로")
    parser.add_argument("--after", type=str, default=None, help="바닥 충돌 추가 후 run 경로")
    parser.add_argument("--out", type=str, default="runs/ground_contact_comparison.png")
    parser.add_argument("--smooth", type=int, default=5, help="스무딩 윈도우")
    args = parser.parse_args()

    runs_dir = Path(__file__).resolve().parent.parent / "runs"

    # 기본: 대표 2개 run 자동 선택
    if args.before is None or args.after is None:
        candidates = sorted(runs_dir.glob("sac_P_*"), key=lambda x: x.stat().st_mtime)
        # tb 있는 run만
        with_tb = [r for r in candidates if (r / "tb").exists() and r.name != "ground_contact_comparison.png"]
        if len(with_tb) < 2:
            print("비교할 run이 2개 이상 필요합니다. --before, --after로 지정하세요.")
            return
        # 가장 오래된 것 = before, 가장 최근 것 = after (또는 적절히 선택)
        args.before = str(with_tb[0])
        args.after = str(with_tb[-1])
        print(f"[자동 선택] before: {Path(args.before).name}")
        print(f"[자동 선택] after:  {Path(args.after).name}")

    tags = ["rollout/ep_rew_mean", "rollout/ep_len_mean"]
    data = {}
    for label, path in [("Before (no ground contact)", args.before), ("After (ground contact)", args.after)]:
        data[label] = {}
        for tag in tags:
            try:
                steps, vals = load_scalar(path, tag)
                data[label][tag] = (steps, vals)
                if len(steps) > 0:
                    print(f"  {label} {tag}: {len(steps)} pts, step {steps.min():.0f}~{steps.max():.0f}")
            except Exception as e:
                print(f"[WARN] {label} {tag}: {e}")
                data[label][tag] = (np.array([]), np.array([]))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    colors = {"Before (no ground contact)": "C0", "After (ground contact)": "C1"}
    for label in data:
        for ax, tag, ylabel in zip(
            axes,
            tags,
            ["Episode Reward (mean)", "Episode Length (mean)"],
        ):
            steps, vals = data[label][tag]
            if len(steps) == 0:
                continue
            w = args.smooth
            if len(vals) >= w:
                n = len(vals) - w + 1
                steps_s = steps[w - 1 :]
                vals_s = np.convolve(vals, np.ones(w) / w, mode="valid")
            else:
                steps_s, vals_s = steps, vals
            ax.plot(steps_s, vals_s, label=label, color=colors.get(label, "gray"), lw=2)
            ax.set_ylabel(ylabel)
            ax.legend(loc="best", fontsize=8)
            ax.grid(True, alpha=0.3)

    axes[0].set_xlabel("Timesteps")
    axes[1].set_xlabel("Timesteps")
    fig.suptitle("Training: Before vs After Ground Contact Addition", fontsize=12)
    plt.tight_layout()
    plt.savefig(args.out, dpi=120, bbox_inches="tight")
    print(f"[저장] {args.out}")
    plt.close()


if __name__ == "__main__":
    main()
