"""비드 검사 AI 를 만들고 잰다. 물리 실행 기록(테이크)의 실제 아크 궤적으로 만든 비드를 쓴다.

    python scripts/check_beads.py            # 결과: logs/bead_check/eval.jsonl

배우기 = 고정·AMR 의 정상 비드, 한계 = 로봇개의 정상 비드, 시험 = 배우지도 한계에 쓰지도 않은 스파이더 비드에 결함을 넣은 것.
셋 다 도면대로의 홈과, 같은 궤적을 0~8 mm 로 벌어지는 틈의 계획(fill.plan)으로 쌓은 것을 함께 쓴다. 끝으로 벌어진 틈을 물리로 용접한 기록도 본다.
"""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from weldsim import fill                                                  # noqa: E402
from weldsim.bead import Bead, Defect, build_bead, pass_levels            # noqa: E402
from weldsim.bead_check import Bank, on_surface, scan                     # noqa: E402
from weldsim.records import WeldRecord                                    # noqa: E402
from weldsim.sensor import seam_frame                                     # noqa: E402
from weldsim.take import load_take                                        # noqa: E402
from weldsim.wps import load_wps                                          # noqa: E402

TRAIN, HOLD, TEST = ("fixed_floor", "fixed_site", "amr_deck"), ("quadruped_rack",), ("spider_shell",)
REAL = ("amr_deck__yield", "spider_shell__yield", "quadruped_rack__yield", "quadruped_rack__gap")      # 물리로 용접한 벌어진 틈 (구간 하나짜리)


def beads(name: str) -> list[tuple]:
    """테이크에 있는 마지막 패스마다 (정상 비드, 용접선, WPS). 보수로 짧게 다시 용접한 것은 뺀다."""
    t = load_take(ROOT / "logs" / "takes" / f"{name}.npz")
    wps, out = t["wps"], []
    i = np.flatnonzero(t["arc_pass"] == wps.passes - 1)
    for r in np.split(i, np.flatnonzero(np.diff(i) > 1) + 1):
        if len(r) and np.linalg.norm(t["arc"][r[-1]] - t["arc"][r[0]]) > 0.05:
            out.append((build_bead(t["arc"][r], wps, wps.passes - 1, float(np.median(np.diff(t["t"])))), t["seam"], wps))
    return out


def opened(bead, seam, wps, rng) -> tuple:
    """같은 궤적을 벌어지는 틈의 계획으로 쌓은 비드 (폭만 자리마다 달라진다)."""
    a, b = (seam_frame(seam, bead.segments[i].center)[0] * 1000 for i in (0, -1))
    now = next(w for w in map(load_wps, sorted((ROOT / "config" / "wps").glob("*.json"))) if w.wps_id == wps.wps_id)      # 예전 기록의 WPS 에는 허용 틈이 없다
    job = fill.plan(now, [sorted((a, b)), rng.uniform(0, now.root_gap_mm.hi, 2).tolist()])
    return Bead([replace(x, pass_index=job.passes - 1) for x in bead.segments]), seam, job


def strips(names, rng, flat: int = 3, gaps: int = 12) -> list[np.ndarray]:
    """정상 비드의 높이 지도들: 비드마다 도면대로 flat 번, 벌어진 틈으로 gaps 번."""
    return [scan(*(opened(*b, rng) if k >= flat else b), rng)[1] for x in names for b in beads(x) for k in range(flat + gaps)]


def main():
    rng = np.random.default_rng(0)
    bank = Bank(strips(TRAIN, rng), strips(HOLD, rng))
    out = ROOT / "logs" / "bead_check" / "eval.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.unlink(missing_ok=True)
    rec = WeldRecord(out)
    for gap in (False, True):
        test = [b for name in TEST for b in beads(name)]
        pick = lambda k: opened(*test[k % len(test)], rng) if gap else test[k % len(test)]                           # noqa: E731
        maps = [scan(*pick(k), rng) for k in range(20 * len(test))]
        meters, false = sum(np.ptp(s) for s, _ in maps) / 1000, sum(len(bank.spots(*m)) for m in maps)
        rec.log("BEAD_CHECK_NORMAL", open_gap=gap, train=TRAIN, held=HOLD, test=TEST, bank_rows=len(bank.rows), limit_mm=bank.limit, meters=meters, false_alarms=false)
        print(f"{'벌어진 틈' if gap else '도면대로'}: 은행 {len(bank.rows)}줄, 한계 {bank.limit:.3f} mm. 정상 비드 {meters:.1f} m 에서 잘못 알린 곳 {false}")
        for kind, sizes in {"porosity": (0.5, 0.75, 1.0, 1.5, 2.0), "undercut": (0.25, 0.5, 1.0, 2.0), "lack_of_fusion": (3.0,)}.items():
            for size in sizes:
                hit = n = 0
                for k in range(200):
                    bead, seam, wps = pick(k)
                    d = Defect(kind, bead.segments[rng.integers(4, len(bead.segments) - 4)].center, size)
                    s, z = scan(Bead(bead.segments, [d]), seam, wps, rng)
                    at = seam_frame(seam, d.position)[0] * 1000
                    hit += any(a - 3 <= at <= b + 3 for a, b, _ in bank.spots(s, z))
                    n += 1
                rec.log("BEAD_CHECK", open_gap=gap, kind=kind, size_mm=size, found=hit, tried=n, visible=on_surface(d, seam, wps))
                print(f"  {kind:15s} {size:4.2f} mm: {hit}/{n} 찾음")
    for name in REAL:
        start = load_take(ROOT / "logs" / "takes" / f"{name}.npz")["meta"]["gap_from_m"] * 1000
        for bead, seam, wps in beads(name):
            move = lambda p: [(np.array(p[0]) + start).tolist(), p[1]]                                               # noqa: E731
            job = replace(wps, gap_mm=move(wps.gap_mm), filled_mm=wps.filled_mm and [wps.filled_mm[0], *move(wps.filled_mm[1:3]), *wps.filled_mm[3:]])
            s, z = scan(bead, seam, job, rng)
            rec.log("BEAD_CHECK_REAL", take=name, passes=wps.passes, gap_mm=[min(wps.gap_mm[1]), max(wps.gap_mm[1])], meters=float(np.ptp(s)) / 1000, worst_mm=float(bank.score(z).max()), false_alarms=len(bank.spots(s, z)))
            print(f"물리 기록 {name}: {np.ptp(s):.0f} mm, 가장 큰 차이 {bank.score(z).max():.2f} mm, 잘못 알린 곳 {len(bank.spots(s, z))}")


if __name__ == "__main__":
    main()
