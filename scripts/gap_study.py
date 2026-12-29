"""틈이 제각각인 이음을 여러 로봇이 끝까지 채우는지 견준다 (오프라인, T25).

    nice -n 19 python3 scripts/gap_study.py --jobs 10        # 표를 찍고 logs/fill/study.jsonl 에 남긴다

세 가지를 견준다:
  옛 방식      틈을 재지 않고 두 패스 (T24 까지의 WPS)
  한 번 재기   용접 전에 틈을 재어 패스 수와 속도를 정한다 (fill.plan)
  두 번 재기   거기에 더해 마지막 층 앞에서 높이를 다시 잰다 (fill.replan)
--shrink 0.5 를 주면 층을 쌓을 때마다 틈이 좁아지는 실제(입열 1 kJ/mm 에 0.5 mm)에서 두 번 재기만 돌리고 study_shrink.jsonl 에 남긴다.
옛 방식은 경로와 상관없이 쌓이는 양이 정해져 있어 계산만 한다.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import run_offline  # noqa: E402
from weldsim.groove import VGroove  # noqa: E402
from weldsim.sensor import GrooveWorld  # noqa: E402

ROBOTS = [("fixed", "floor"), ("amr", "deck"), ("amr", "column"), ("quadruped", "rack"), ("spider", "wall"), ("spider", "shell"), ("spider", "ceiling"), ("vacuum", "wall")]
GAPS = [(0, 0), (6, 6), (1, 5), (0, 7)]
CASES = [(1.0, True), (0.85, False), (0.85, True)]                   # (실제 용착 효율, 마지막 층 앞에서 다시 재는가)
OLD_MM2 = 2 * 1.2 ** 2 * np.pi / 4 * 120 * 200 / 220 / 4.0          # 두 패스, PQR 이 고른 200 A · 4 mm/s


def one(job) -> dict:
    (base, surface), gap, eff, second, seed, shrink = job
    GrooveWorld.sees_bead = second
    out = run_offline.run(base, surface, seed, None, True, 20.0, 0.5, gap, eff, shrink)
    seam = run_offline.make_seam(surface)
    at = run_offline.uneven_gap(*gap, seam.length, seed, seam.ring)
    g = VGroove(12.0, 60.0, np.array([float(at(s)) for s in np.linspace(0, seam.length, 50)]))
    return {"base": base, "surface": surface, "gap_mm": gap, "yield": eff, "shrink_mm_kj": shrink, "second_look": second, "seed": seed,
            "state": out["final_state"], "segments": out["segments"], "old_underfill_mm": round(float((12 - g.fill_level(OLD_MM2 * eff)).max()), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--shrink", type=float, default=0.0, help="입열 1 kJ/mm 마다 틈이 좁아지는 양 [mm]")
    a = ap.parse_args()
    cases = [c for c in CASES if c[1]] if a.shrink else CASES
    todo = [(r, g, e, k, s, a.shrink) for s in range(a.seeds) for r in ROBOTS for g in GAPS for e, k in cases]
    out = ROOT / "logs" / "fill" / ("study_shrink.jsonl" if a.shrink else "study.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with Pool(a.jobs) as pool, out.open("w", encoding="utf-8") as f:
        for r in pool.imap_unordered(one, todo):
            rows.append(r)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
    for e, k in cases:
        segs = [s for r in rows if (r["yield"], r["second_look"]) == (e, k) for s in r["segments"]]
        low = [s["underfill_mm"] for s in segs if s["underfill_mm"] is not None]
        print(f"용착 효율 {e:g}, {'두 번' if k else '한 번'} 재기: 구간 {len(segs)}, 합격 {sum(bool(s['pass']) for s in segs)}, 멈춤 {sum('stop' in s for s in segs)}, "
              f"가장 낮은 자리 판 위 {-max(low):+.2f} mm, RMS 최대 {max(s['rms_mm'] for s in segs if s['rms_mm'] is not None):.2f} mm")
    for e in (1.0, 0.85):
        old = [r["old_underfill_mm"] for r in rows if r["yield"] == e]
        print(f"용착 효율 {e:g}, 옛 방식(두 패스): 가장 덜 찬 자리가 판보다 {min(old):.1f}~{max(old):.1f} mm 낮음")


if __name__ == "__main__":
    main()
