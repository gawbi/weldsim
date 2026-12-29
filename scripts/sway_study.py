"""로봇개의 몸통이 얼마나 흔들려도 용접이 되는가 (오프라인, 첫 패스 0.5 m).

    nice -n 19 python3 scripts/sway_study.py --jobs 8        # 표를 찍고 logs/dog/sway.jsonl 에 남긴다

흔들림의 크기와 빠르기, 팔이 명령을 따라가는 늦음을 바꿔 가며 경로 오차를 잰다. 기울기도 크기에 비례해 키운다 (3 mm 에 0.26도).
지금 쓰는 값(3 mm, 1분에 한 번)은 다리를 고정하고 선 물리 실행에서 잰 것이다. 균형을 잡으며 서는 실물 로봇개의 몸통 오차는 1.6~2.0 cm 로 보고된다
(arXiv 2611.22695, 2612.00607). 늦음은 순수 지연으로 넣었고, 공장 OPTi3 의 실제 값은 모른다.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import deque
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from run_offline import make_base, make_seam, random_site_error  # noqa: E402
from weldsim.executor import KinematicExecutor  # noqa: E402
from weldsim.records import WeldRecord  # noqa: E402
from weldsim.robot import Q_HOME, load_chain  # noqa: E402
from weldsim.seam import torch_trajectory  # noqa: E402
from weldsim.sensor import SeamNotFound, make_tracker  # noqa: E402
from weldsim.workflow import WeldWorkflow, WorkflowConfig  # noqa: E402
from weldsim.wps import load_wps  # noqa: E402


class Late(KinematicExecutor):
    """명령이 lag_s 뒤에 관절에 나타난다."""
    lag_s = 0.0

    def drive(self, q, dt, wps, arc_pass):
        if not hasattr(self, "_queue"):
            self._queue = deque()
        self._queue.append((self.now(), np.array(q)))
        while len(self._queue) > 1 and self._queue[1][0] <= self.now() - self.lag_s + 1e-9:
            self._queue.popleft()
        super().drive(self._queue[0][1], dt, wps, arc_pass)


def one(job) -> dict:
    amp_mm, hz, lag_s, seed = job
    rng = np.random.default_rng(seed)
    wps, seam = load_wps(ROOT / "config" / "wps" / "1G.json"), make_seam("rack")
    err = random_site_error(seam, 0.02, np.radians(0.5), np.random.default_rng(seed + 1000))
    base = make_base("quadruped", rng, "rack")
    base.sway_amp, base.sway_hz, base.tilt_amp = amp_mm / 1000, hz, np.radians(0.26 * amp_mm / 3)
    ex = Late(load_chain(), Q_HOME, make_tracker(seam.transformed(err), wps, rng))
    ex.lag_s = lag_s
    wf = WeldWorkflow(wps, seam, base, ex, WorkflowConfig(seed=seed), site_error=err)
    seg = wf._segments()[0]
    wf._move_base(seg)
    times, poses = torch_trajectory(seg, wps, wf.dt)
    out = {"amp_mm": amp_mm, "hz": hz, "lag_s": lag_s, "seed": seed}
    try:
        arc, info = ex.run(wf.base, times, poses, wps, arc_pass=0, seam=seg)
    except (SeamNotFound, RuntimeError) as e:
        return out | {"stopped": str(e)}
    k = round(lag_s / wf.dt)                                      # 늦은 만큼 시각을 맞춰 견준다: 위빙이 통째로 늦는 것은 홈에서 벗어난 것이 아니다
    e = wf._path_error(arc[k:], poses[:len(poses) - k], seg)[0]
    return out | {"rms_mm": round(float(np.sqrt(np.mean(e ** 2))), 3), "max_mm": round(float(e.max()), 3), "misses": info["laser_misses"], "reads": info["laser_reads"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    amps, rates, lags = (3.0, 10.0, 20.0), (1 / 60, 0.2, 0.5, 1.0), (0.0, 0.05, 0.1)
    out = ROOT / "logs" / "dog" / "sway.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.unlink(missing_ok=True)
    rec, rows = WeldRecord(out), []
    with Pool(a.jobs) as pool:
        for r in pool.imap_unordered(one, [(m, f, g, s) for s in range(a.seeds) for m in amps for f in rates for g in lags]):
            rows.append(r)
            rec.log("SWAY", **r)
    for g in lags:
        for m in amps:
            cells = []
            for f in rates:
                mine = [r for r in rows if (r["amp_mm"], r["hz"], r["lag_s"]) == (m, f, g)]
                ok = [r for r in mine if "rms_mm" in r]
                cells.append(f"{np.mean([r['rms_mm'] for r in ok]):.2f}/{max(r['max_mm'] for r in ok):.2f}" + (f"({len(ok)}/{len(mine)})" if len(ok) < len(mine) else "") if ok else "멈춤")
            print(f"늦음 {g * 1000:3.0f} ms, 흔들림 {m:2.0f} mm: " + "  ".join(f"{f:.2f}Hz {c}" for f, c in zip(rates, cells)))


if __name__ == "__main__":
    main()
