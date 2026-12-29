"""가상 단지의 이음 전부를 오프라인으로 용접한다 (T9 누적 통계의 원본 기록).

    nice -n 19 python3 scripts/run_plant.py --jobs 12            # 중간에 멈춰도 다시 돌리면 남은 것만 한다

이음마다 logs/plant/<이음 번호>.jsonl 하나. 첫 줄 JOB 에 구역·로봇·일정(ready, done)이 들어간다.
WPS 가 없거나 로봇이 설 수 없는 이음은 용접하지 않고 사유만 남긴다. 합계는 weldsim/stats.py 가 이 기록에서 계산한다.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from weldsim.records import WeldRecord  # noqa: E402
from weldsim.site.targets import SiteTargets  # noqa: E402
from weldsim.stats import plant_totals  # noqa: E402
from weldsim.workflow import WeldWorkflow, WorkflowConfig  # noqa: E402
from weldsim.wps import find_wps  # noqa: E402

OUT = ROOT / "logs" / "plant"
_site: SiteTargets | None = None


def _init():
    global _site
    _site = SiteTargets()


def weld(i: int) -> str:
    s = _site.site.seams[i]
    final, part = OUT / f"{s.name}.jsonl", OUT / f"{s.name}.part"
    if final.exists():
        return s.name
    part.unlink(missing_ok=True)
    job, rec = _site.job(s), WeldRecord(part)
    rec.log("JOB", **job.info, ready=round(s.ready, 5), done=round(s.done, 5))
    wps = find_wps(ROOT / "config" / "wps", job.info["base_metal"], s.position)
    if wps is None:
        rec.log("ABORT", reason=f"{job.info['base_metal']}/{s.position} WPS 없음")
    else:
        WeldWorkflow(wps, job.seam, job.base, job.make_executor(wps), WorkflowConfig(max_segment_m=0.55, seed=i), rec, site_error=job.site_error).run()
    part.rename(final)                                # 끝까지 간 것만 세도록
    return s.name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--only", default="", help="이음 번호가 이 글자로 시작하는 것만")
    ap.add_argument("--skip", default=None, help="이 글자로 시작하는 것은 빼고")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    _init()
    todo = [i for i, s in enumerate(_site.site.seams) if s.name.startswith(a.only) and not (a.skip and s.name.startswith(a.skip))]
    t0 = time.time()
    with Pool(a.jobs, _init) as pool:
        for n, _ in enumerate(pool.imap_unordered(weld, todo), 1):
            if n % 100 == 0:
                print(f"{n}/{len(todo)} {time.time() - t0:.0f}초", flush=True)
    print(json.dumps(plant_totals(OUT), ensure_ascii=False))


if __name__ == "__main__":
    main()
