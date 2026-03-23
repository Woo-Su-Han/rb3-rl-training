#!/usr/bin/env python3
"""학습 상태 로그 읽기: tfevents + eval npz."""
from __future__ import annotations

from pathlib import Path

import numpy as np

try:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
except ImportError:
    EventAccumulator = None


def find_tb_dir(run_path: Path) -> Path | None:
    tb = run_path / "tb"
    if not tb.exists():
        return None
    for sub in tb.iterdir():
        if sub.is_dir():
            return sub
    return None


def load_last_scalars(run_path: Path, tags: list[str]) -> dict:
    tb_dir = find_tb_dir(run_path)
    if tb_dir is None or EventAccumulator is None:
        return {}
    acc = EventAccumulator(str(tb_dir), size_guidance={"scalars": 0})
    acc.Reload()
    out = {}
    for tag in tags:
        if tag in acc.Tags().get("scalars", []):
            events = acc.Scalars(tag)
            if events:
                out[tag] = {"step": events[-1].step, "value": events[-1].value}
    return out


def main():
    runs_dir = Path(__file__).resolve().parent.parent / "runs"
    tags = ["rollout/ep_rew_mean", "rollout/ep_len_mean", "rollout/rew_100_mean", "rollout/sr_pos_mean", "rollout/sr_pose_mean", "time/total_timesteps"]

    # 최근 run (After - ground contact)
    after_run = runs_dir / "sac_P_seed1716117109_20260313_082206"
    before_run = runs_dir / "sac_P_seed1692555210_20260313_014924"

    print("=" * 60)
    print("학습 상태 요약")
    print("=" * 60)

    for label, run_path in [("After (ground contact, 300k)", after_run), ("Before (no ground contact, ~77k)", before_run)]:
        if not run_path.exists():
            continue
        print(f"\n[{label}] {run_path.name}")
        print("-" * 40)

        # tfevents
        scalars = load_last_scalars(run_path, tags)
        for tag, v in scalars.items():
            name = tag.split("/")[-1]
            print(f"  {name}: {v['value']:.3f}  (step {v['step']:,})")

        # eval
        eval_path = run_path / "eval" / "evaluations.npz"
        if eval_path.exists():
            d = dict(np.load(eval_path))
            for key in ["episode_rewards", "results", "rewards"]:
                if key in d:
                    r = np.array(d[key]).flatten()
                    if len(r) > 0:
                        print(f"  eval_mean_reward: {r.mean():.2f} +/- {r.std():.2f}  (n={len(r)})")
                        break
            for key in ["ep_lengths", "ep_length"]:
                if key in d:
                    el = np.array(d[key]).flatten()
                    if len(el) > 0:
                        print(f"  eval_mean_ep_len: {el.mean():.1f} +/- {el.std():.1f}")
                        break

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
