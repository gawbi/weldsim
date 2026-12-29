"""로봇개 서기 시험: 파이프랙 통로 위에서 걷기 → 서기(다리를 고정하고 몸통 낮추기)를 되풀이한다.

    ~/isaacsim62_env/bin/python -m weldsim.isaac.dog_check --seed 1 --times 10      # logs/dog/stand.jsonl 에 쌓인다

서는 동안 가장 많이 기운 각도와, 로봇이 아는 몸통 자리가 목표에서 벗어난 양을 잰다. 통로는 높이 5.75 m 라 넘어지면 떨어진다.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--times", type=int, default=10)
    ap.add_argument("--policy", default=None, help="보행 정책 npz (기본: assets/b2/policy.npz)")
    a = ap.parse_args()

    from weldsim.isaac import app as simapp
    simapp.launch(headless=True)
    from run_offline import make_base, make_seam
    from weldsim.bases import dog_model as dog
    from weldsim.groove import groove_of
    from weldsim.isaac.dog import setup
    from weldsim.records import WeldRecord
    from weldsim.seam import Seam
    from weldsim.wps import load_wps
    rng, jitter = np.random.default_rng(a.seed), np.random.default_rng(a.seed + 100)
    seam = make_seam("rack")
    _, base = setup(seam, groove_of(load_wps(ROOT / "config" / "wps" / "1G.json")), rng, np.eye(4), make_base("quadruped", rng, "rack"),
                    start=(5.6, 0.1, seam.points[0, 2]))
    if a.policy:
        base.policy = dog.WalkPolicy(a.policy)
    rec = WeldRecord(ROOT / "logs" / "dog" / "stand.jsonl")
    goal = base.approach_pose(Seam(seam.sample(seam.length / 2 + np.linspace(-0.2, 0.2, 10))[0], seam.surface_normal), 0.45)
    tilts = []                                        # 서는 동안의 기울기 [도]
    base.on_frame.append(lambda: base.walking or tilts.append(np.degrees(np.arccos(min(base.true_pose(0.0)[2, 2], 1.0)))))
    for k in range(a.times):
        g = goal.copy()
        g[:2, 3] += [jitter.uniform(-0.25, 0.0), jitter.uniform(-0.05, 0.05)]
        tilts.clear()
        why, miss = None, None
        try:
            base.move_to(g)
            miss = (1000 * (base.measured_pose(0.0)[:2, 3] - g[:2, 3])).round(1).tolist()
        except (RuntimeError, ValueError) as e:
            why = str(e)
        rec.log("DOG_STAND", seed=a.seed, k=k, policy=a.policy or "assets/b2/policy.npz", ok=why is None, reason=why,
                tilt_max_deg=round(float(max(tilts, default=0.0)), 1), miss_xy_mm=miss, unstuck=base.unstuck)
        print("OK" if why is None else "OK 실패", a.seed, k, f"최대 기울기 {max(tilts, default=0.0):.1f}도, 자리 오차 {miss} mm", why or "", flush=True)
        if why:
            break
    simapp.close()


if __name__ == "__main__":
    main()
