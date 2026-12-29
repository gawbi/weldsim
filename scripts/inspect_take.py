"""물리 실행 기록(테이크)의 비드를 검사 AI 로 훑는다: 구간마다 보수 전과 후.

    python scripts/inspect_take.py amr_deck      # logs/bead_check/amr_deck.jsonl (판정), amr_deck.npz (높이 지도와 점수)

배울 때 이 테이크의 비드는 뺀다. 실행 중에 판정한 것이 아니라 끝난 실행을 다시 본 것이다 (합격 판정은 inspection.py 의 규칙이 했다).
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from check_beads import beads, strips                                             # noqa: E402
from weldsim.bead import Bead, Defect, build_bead                         # noqa: E402
from weldsim.bead_check import Bank, on_surface, scan                     # noqa: E402
from weldsim.hud import load_events                                       # noqa: E402
from weldsim.records import WeldRecord                                    # noqa: E402
from weldsim.sensor import seam_frame                                     # noqa: E402
from weldsim.take import load_take                                        # noqa: E402

TAKES, HOLD = ("fixed_floor", "fixed_site", "amr_deck", "spider_shell"), "quadruped_rack"


def final_runs(t) -> list[np.ndarray]:
    """마지막 패스를 한 번에 그은 묶음들의 프레임 번호 (시간 순)."""
    i = np.flatnonzero(t["arc_pass"] == t["wps"].passes - 1)
    return [r for r in np.split(i, np.flatnonzero(np.diff(i) > 1) + 1) if len(r)]


def main(name: str):
    rng, t = np.random.default_rng(0), load_take(ROOT / "logs" / "takes" / f"{name}.npz")
    train = [x for x in TAKES if x != name]
    bank = Bank(strips(train, rng), strips([HOLD], rng))
    wps, seam, ev, dt = t["wps"], t["seam"], load_events(ROOT / t["meta"]["record"]), float(np.median(np.diff(t["t"])))
    out, maps = ROOT / "logs" / "bead_check" / f"{name}.jsonl", {}
    out.unlink(missing_ok=True)
    rec = WeldRecord(out)
    rec.log("BEAD_CHECK_BANK", take=name, record=t["meta"]["record"], train=train, held=HOLD, rows=len(bank.rows), limit_mm=round(bank.limit, 3))
    at = lambda p: seam_frame(seam, np.asarray(p))[0] * 1000                                                          # noqa: E731
    runs, now = final_runs(t), -1.0
    for e in (e for e in ev if e["step"] in ("INSPECT", "REPAIR")):
        mine = [r for r in runs if now < t["t"][r[0]] <= e["sim_t"]]                                                # 이 판정 전에 새로 그은 것
        now = e["sim_t"]
        new = [s for r in mine for s in build_bead(t["arc"][r], wps, wps.passes - 1, dt).segments]
        if e["step"] == "INSPECT":
            segments = new
        else:                                                                                                       # 갈아내고 다시 채운 자리만 새 비드로 바뀐다
            spans = [(at(t["arc"][r[0]]), at(t["arc"][r[-1]])) for r in mine]
            segments = [s for s in segments if not any(a <= at(s.center) <= b for a, b in spans)] + new
        defects = [Defect(d["kind"], np.array(d["position"]), d["size_mm"]) for d in e["defects"]]
        s, z = scan(Bead(segments, defects), seam, wps, rng)
        spots, key = bank.spots(s, z), f"{e['segment']}_{'before' if e['step'] == 'INSPECT' else 'after'}"
        maps |= {f"s_{key}": s, f"z_{key}": z, f"score_{key}": bank.score(z)}
        seen = [d for d in defects if on_surface(d, seam, wps)]
        hit = [bool(any(a - 3 <= at(d.position) <= b + 3 for a, b, _ in spots)) for d in seen]
        rec.log("BEAD_CHECK_SCAN", key=key, segment=e["segment"], from_mm=round(float(s[0]), 1), to_mm=round(float(s[-1]), 1), spots=spots,
                surface_defects=[{"kind": d.kind, "size_mm": d.size_mm, "at_mm": round(float(at(d.position)), 1), "found": h} for d, h in zip(seen, hit)])
        print(key, f"{np.ptp(s):.0f} mm, 알린 곳 {spots}, 표면 결함", [(d.kind, d.size_mm, h) for d, h in zip(seen, hit)])
    np.savez_compressed(out.with_suffix(".npz"), **maps)


if __name__ == "__main__":
    main(sys.argv[1])
