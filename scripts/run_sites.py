"""무작위 현장 N 개를 오프라인으로 일괄 실행 (T4 완료 기준, 학습 데이터 수집용).

    python scripts/run_sites.py --n 100 --jobs 8

현장마다 구조물·이음·BIM 오차(±50 mm, ±1도)·장애물이 다르다. 결과는 logs/sites/<seed>.jsonl 과 logs/sites/summary.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from weldsim.executor import KinematicExecutor  # noqa: E402
from weldsim.records import WeldRecord  # noqa: E402
from weldsim.robot import Q_HOME, load_chain  # noqa: E402
from weldsim.sensor import make_tracker  # noqa: E402
from weldsim.site import random_cell  # noqa: E402
from weldsim.site.targets import base_metal, make_base  # noqa: E402
from weldsim.workflow import WeldWorkflow, WorkflowConfig  # noqa: E402
from weldsim.wps import find_wps  # noqa: E402


def run_one(args) -> dict:
    seed, kind, out = args
    _, progress, pick, base_name = random_cell(seed, kind)
    rng = np.random.default_rng(seed)
    wps = find_wps(ROOT / "config" / "wps", base_metal(pick.name), pick.position)
    base = make_base(base_name, pick, rng)
    log = Path(out) / f"{seed:05d}.jsonl"
    log.unlink(missing_ok=True)
    rec = WeldRecord(log)
    rec.log("CELL", seed=seed, kind=kind or "random", seam=pick.name, position=pick.position, base=base_name, progress=progress)
    wf = WeldWorkflow(wps, pick.seam, base, KinematicExecutor(load_chain(), Q_HOME, make_tracker(pick.real, wps, rng)),
                      WorkflowConfig(seed=seed), rec, site_error=pick.as_built)
    res = wf.run()
    insp = res[0].inspection if res else None
    last = rec.events[-1]
    q = next((e for e in rec.events if e["step"] == "QUALIFY"), {})
    return {"seed": seed, "base": base_name, "position": pick.position, "seam": pick.name, "state": wf.state.name,
            "passed": bool(insp and insp.passed), "rms_mm": None if insp is None else round(insp.path_rms_mm, 3),
            "max_mm": None if insp is None else round(insp.path_max_mm, 3), "repairs": res[0].repairs if res else 0,
            "qualify_rms_mm": None if not q else round(q["rms_mm"], 3), "ik_fail": q.get("ik_fail_ratio"),
            "reason": (insp.reasons[:2] if insp and not insp.passed else last.get("reason"))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--kind", default=None)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--out", default=str(ROOT / "logs" / "sites"))
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    t0, rows = time.time(), []
    with Pool(a.jobs) as pool:
        for r in pool.imap_unordered(run_one, [(a.start + i, a.kind, a.out) for i in range(a.n)]):
            rows.append(r)
            if not r["passed"]:
                print(json.dumps(r, ensure_ascii=False), flush=True)
    rows.sort(key=lambda r: r["seed"])
    groups = defaultdict(list)
    for r in rows:
        groups[f"{r['base']}/{r['position']}"].append(r)
    summary = {"n": len(rows), "passed": sum(r["passed"] for r in rows), "seconds": round(time.time() - t0, 1),
               "groups": {k: {"n": len(v), "passed": sum(r["passed"] for r in v),
                              "rms_mm_median": round(float(np.median([r["rms_mm"] for r in v if r["rms_mm"] is not None] or [np.nan])), 3)}
                          for k, v in sorted(groups.items())}}
    Path(a.out, "summary.json").write_text(json.dumps({**summary, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
