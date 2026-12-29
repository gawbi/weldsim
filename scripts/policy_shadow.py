"""학습 정책(base-v1)을 그림자로 돌려 레이저 추적기와 견준다. 토치는 추적기가 몬다.

    python scripts/policy_shadow.py --seeds 5                # 여섯 조합 × 5, logs/policy/shadow.jsonl
"""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from run_offline import POSITION, make_base, make_seam, random_site_error            # noqa: E402
from weldsim.executor import KinematicExecutor                                        # noqa: E402
from weldsim.records import WeldRecord                                                # noqa: E402
from weldsim.robot import Q_HOME, load_chain                                          # noqa: E402
from weldsim.seam_policy import Shadow                                                # noqa: E402
from weldsim.sensor import SeamNotFound, make_tracker                                 # noqa: E402
from weldsim.workflow import WeldWorkflow, WorkflowConfig                             # noqa: E402
from weldsim.seam import torch_trajectory                                             # noqa: E402
from weldsim.wps import load_wps                                                      # noqa: E402

COMBOS = [("fixed", "floor"), ("amr", "floor"), ("quadruped", "rack"), ("spider", "wall"), ("spider", "shell"), ("spider", "ceiling")]


def one(job):
    base_name, surface, seed = job
    rng = np.random.default_rng(seed)
    wps, seam = load_wps(ROOT / "config" / "wps" / f"{POSITION[surface]}.json"), make_seam(surface)
    err = random_site_error(seam, 0.05, np.radians(1.0), np.random.default_rng(seed + 1000))
    ex = KinematicExecutor(load_chain(), Q_HOME, make_tracker(seam.transformed(err), wps, rng))
    shadow = Shadow(ex)
    wf = WeldWorkflow(wps, seam, make_base(base_name, rng, surface), ex, WorkflowConfig(seed=seed), site_error=err)
    seg = wf._segments()[0]
    wf._move_base(seg)
    times, poses = torch_trajectory(seg, wps, wf.dt)
    out = dict(base=base_name, surface=surface, seed=seed, policy_sha256=shadow.policy.sha256[:16], policy_drives=False)
    try:
        ex.run(wf.base, times, poses, wps, arc_pass=0, seam=seg)
    except SeamNotFound as e:
        return out | {"lost": str(e)}
    for name, arc in shadow.paths(seg, wps, wf.dt).items():
        e = wf._path_error(arc, poses, seg)[0]
        out |= {f"{name}_rms_mm": round(float(np.sqrt(np.mean(e ** 2))), 4), f"{name}_max_mm": round(float(e.max()), 4)}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=10)
    a = ap.parse_args()
    out = ROOT / "logs" / "policy" / "shadow.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.unlink(missing_ok=True)
    rec = WeldRecord(out)
    jobs = [(*c, s) for c in COMBOS for s in range(a.seeds)]
    with ProcessPoolExecutor(a.jobs) as ex:
        rows = list(ex.map(one, jobs))
    for r in rows:
        rec.log("POLICY_SHADOW", **r)
    print(f"{'':22s}  추적기 rms/max      정책 rms/max      직선 맞춤(학습 없음)   기준선만 rms/max   [mm]")
    for c in COMBOS:
        mine = [r for r in rows if (r["base"], r["surface"]) == c and "lost" not in r]
        cell = lambda n: f"{np.mean([r[n + '_rms_mm'] for r in mine]):6.3f} /{max(r[n + '_max_mm'] for r in mine):6.3f}"       # noqa: E731
        print(f"{c[0] + '·' + c[1]:22s} {cell('tracker')}   {cell('policy')}   {cell('fit')}   {cell('line')}    ({len(mine)}/{a.seeds})")
