"""아크 빛 속에서 카메라로 읽은 레이저 줄로 토치를 몰아 본다: 신경망 ↔ 밝기로 읽기.

    ~/isaacsim62_env/bin/python scripts/stripe_weld.py --seeds 5       # 여섯 조합 × 아크 세기 1~3 × 5, logs/stripe/weld.jsonl

첫 패스 0.5 m, BIM 오차 ±50 mm·±1도. 홈을 놓치면 로봇이 스스로 멈춘다 (stopped).
"""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from run_offline import POSITION, make_base, make_seam, random_site_error            # noqa: E402
from scripts.policy_shadow import COMBOS                                              # noqa: E402
from weldsim import fill                                                              # noqa: E402
from weldsim.executor import KinematicExecutor                                        # noqa: E402
from weldsim.records import WeldRecord                                                # noqa: E402
from weldsim.robot import Q_HOME, load_chain                                          # noqa: E402
from weldsim.seam import torch_trajectory                                             # noqa: E402
from weldsim.sensor import SeamNotFound, make_tracker                                 # noqa: E402
from weldsim.stripe import Eye, Reader, ridges                                        # noqa: E402
from weldsim.workflow import WeldWorkflow, WorkflowConfig                             # noqa: E402
from weldsim.wps import load_wps                                                      # noqa: E402


def one(job):
    import torch
    torch.set_num_threads(1)
    base_name, surface, level, eye, seed = job
    rng = np.random.default_rng(seed)
    wps, seam = load_wps(ROOT / "config" / "wps" / f"{POSITION[surface]}.json"), make_seam(surface)
    wps = fill.plan(wps, [[0.0, 1000 * seam.length], [0.0, 0.0]])          # 실제 순서대로 틈(0)을 잰 뒤의 용접. 안 잰 채로 두면 추적기가 훨씬 넓은 홈까지 받아들여 잡음을 홈으로 읽는다
    err = random_site_error(seam, 0.05, np.radians(1.0), np.random.default_rng(seed + 1000))
    ex = KinematicExecutor(load_chain(), Q_HOME, make_tracker(seam.transformed(err), wps, rng))
    ex.tracker.sensor = Eye(level, ridges if eye == "ridges" else Reader(), rng)
    ex.on_frame.append(ex.tracker.sensor.watch)
    wf = WeldWorkflow(wps, seam, make_base(base_name, rng, surface), ex, WorkflowConfig(seed=seed), site_error=err)
    seg = wf._segments()[0]
    wf._move_base(seg)
    times, poses = torch_trajectory(seg, wps, wf.dt)
    out = dict(base=base_name, surface=surface, seed=seed, eye=eye, arc_level=level)
    try:
        arc, info = ex.run(wf.base, times, poses, wps, arc_pass=0, seam=seg)
    except SeamNotFound as e:
        return out | {"stopped": str(e), "reads": ex.tracker.reads, "misses": ex.tracker.misses}
    e = wf._path_error(arc, poses, seg)[0]
    return out | {"rms_mm": round(float(np.sqrt(np.mean(e ** 2))), 4), "max_mm": round(float(e.max()), 4), "reads": info["laser_reads"], "misses": info["laser_misses"]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--levels", type=float, nargs="+", default=[1.0, 2.0, 3.0])
    a = ap.parse_args()
    out = ROOT / "logs" / "stripe" / "weld.jsonl"
    out.unlink(missing_ok=True)
    rec, rows = WeldRecord(out), []
    jobs = [(*c, lv, eye, s) for lv in a.levels for eye in ("ridges", "net") for c in COMBOS for s in range(a.seeds)]
    with ProcessPoolExecutor(a.jobs) as ex:
        for r in ex.map(one, jobs):
            rows.append(r)
            rec.log("STRIPE_WELD", **r)
    for lv in a.levels:
        for eye in ("ridges", "net"):
            mine = [r for r in rows if r["arc_level"] == lv and r["eye"] == eye]
            done = [r for r in mine if "rms_mm" in r]
            print(f"아크 {lv:g} {eye:6s} 끝까지 {len(done)}/{len(mine)}  RMS 평균 {np.mean([r['rms_mm'] for r in done] or [np.nan]):.3f}  "
                  f"가장 큰 오차 {max([r['max_mm'] for r in done] or [np.nan]):.3f} mm  못 읽음 {sum(r['misses'] for r in mine) / sum(r['reads'] for r in mine):.1%}")
