"""누적 통계: 실행 기록(jsonl)들을 합산한다. 화면에 나가는 숫자는 모두 여기서 온다 (연출용 숫자 없음).

    python -m weldsim.stats                  # 단지 전체 완료 시점
    python -m weldsim.stats --progress 0.4   # 공정 40 % 시점까지
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .hud import load_events

PLANT = Path(__file__).resolve().parents[1] / "logs" / "plant"


def load_jobs(folder: str | Path = PLANT) -> list[dict]:
    """이음 하나 = 기록 파일 하나를 한 줄로 줄인다."""
    out = []
    for p in sorted(Path(folder).glob("*.jsonl")):
        ev = load_events(p)
        rec = [e for e in ev if e["step"] == "RECORD"]
        verdict = {e["segment"]: e for e in ev if e["step"] in ("INSPECT", "REPAIR")}          # 구간마다 마지막 판정
        arc = sum(e["length_mm"] for e in ev if e["step"] == "WELD")
        out.append({**{k: ev[0][k] for k in ("seam_id", "area", "position", "robot", "ready", "done")},
                    "passed_mm": sum(e["length_mm"] for e in rec if e["final_pass"]), "segments": len(rec),
                    "passed": sum(bool(e["final_pass"]) for e in rec), "repairs": sum(e["repairs"] for e in rec), "arc_mm": arc,
                    "rms_mm": [e["rms_mm"] for e in verdict.values()],
                    "why_not": next((e["reason"] for e in ev if e["step"] in ("ABORT", "SEAM_NOT_FOUND")),
                                    next((x for e in ev if e["step"] == "SETTLE" and not e["ok"] for x in e["issues"]), None))})
    return out


def plant_totals(folder: str | Path = PLANT, progress: float = 1.1, jobs: list[dict] | None = None) -> dict:
    """공정 progress 시점의 합계. 완료 = done 이 지난 이음, 가동 로봇 = 그 시점에 용접 중인 이음 수 (이음 하나에 로봇 한 대)."""
    progress = float(progress)                                  # numpy 값이 섞이면 합계가 JSON 으로 안 써진다
    jobs = load_jobs(folder) if jobs is None else jobs
    weldable = [j for j in jobs if j["segments"]]
    done = [j for j in weldable if j["done"] <= progress]
    rms = [r for j in done for r in j["rms_mm"]]
    return {"progress": progress, "seams_total": len(jobs), "seams_for_robots": len(weldable),
            "seams_done": len(done), "segments_done": sum(j["passed"] for j in done), "segments_failed": sum(j["segments"] - j["passed"] for j in done),
            "weld_km": round(sum(j["passed_mm"] for j in done) / 1e6, 4), "arc_km": round(sum(j["arc_mm"] for j in done) / 1e6, 4),
            "repairs": sum(j["repairs"] for j in done), "rms_mm_median": round(float(np.median(rms)), 3) if rms else None,
            "robots_active": sum(j["ready"] <= progress < j["done"] for j in weldable),
            "robots_by_kind": dict(Counter(j["robot"] for j in weldable if j["ready"] <= progress < j["done"])),
            "not_welded": dict(Counter(j["why_not"] for j in jobs if not j["segments"]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--progress", type=float, default=1.1)
    ap.add_argument("--folder", default=str(PLANT))
    a = ap.parse_args()
    print(json.dumps(plant_totals(a.folder, a.progress), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
