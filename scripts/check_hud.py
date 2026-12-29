"""화면 숫자 = 기록 숫자 대조 (T9 완료 기준).

    python scripts/check_hud.py renders/K-S4.hud.jsonl [...]      # 기본: renders/*.hud.jsonl, *.stats.jsonl 전부

shots.py 가 프레임마다 남긴 '화면에 그린 글자와 그 출처'를 원래 기록 파일에서 다시 만들어 비교한다.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from weldsim.hud import load_events  # noqa: E402
from weldsim.stats import load_jobs, plant_totals  # noqa: E402


def check(path: Path) -> list[str]:
    rows = load_events(path)
    if len(rows) == 1:
        print(f"{path.name}: 글자를 그리지 않은 컷")
        return []
    events = load_events(ROOT / rows[0]["record"])
    bad, n = [], 0
    for r in rows[1:]:
        for i, key, value, *src in r["used"]:                    # src: 실행 기록이 아닌 파일에서 온 값 (검사 AI 판독)
            n += 1
            e = (load_events(ROOT / src[0]) if src else events)[i]
            if e.get(key) != value:
                bad.append(f"{r['frame']}번 프레임 {key}: 화면 {value} ≠ 기록 {e.get(key)}")
            shown = r["title"] + r["detail"]
            v = value[0] if isinstance(value, list) and value else value
            text = {"pass_index": lambda: str(v + 1), "rms_mm": lambda: f"{v:.2f}", "reasons": lambda: v, "passes": lambda: f"{v}패스",
                    "level_mm": lambda: f"잰 높이 {min(value):.1f}~{max(value):.1f} mm", "planned_mm": lambda: f"계획 {min(value):.1f}~{max(value):.1f} mm",
                    "gap_min_mm": lambda: f"틈 {v:.1f}~", "gap_max_mm": lambda: f"~{v:.1f} mm",
                    "passed": lambda: "합격" if v else "불합격",
                    "offset_lateral_mm": lambda: f"옆 {v:.1f}", "offset_normal_mm": lambda: f"높이 {v:.1f}",
                    "limit_mm": lambda: f"한계 {v:.2f} mm", "spots": lambda: f"다른 곳 {len(value)}곳" + (f"차이 {', '.join(f'{x[2]:.2f}' for x in value)} mm" if value else ""),
                    "defects": lambda: next(f"{d['size_mm']:.1f} mm" for d in value if d["kind"] == "porosity")}.get(key, lambda: f"{v:.0f}")()
            if text not in shown:
                bad.append(f"{r['frame']}번 프레임 {key}: 글자 '{shown}' 에 {text} 가 없음")
    print(f"{path.name}: 프레임 {len(rows) - 1}개, 값 {n}개 대조, 다른 것 {len(bad)}개")
    return bad


def check_totals(path: Path) -> list[str]:
    """누적 수치 컷: 프레임마다 logs/plant 기록을 다시 합산해 비교한다."""
    rows, jobs = load_events(path), load_jobs()
    bad = [f"{r['frame']}번 프레임: 화면 {k} {r[k]} ≠ 기록 {v}" for r in rows
           for k, v in plant_totals(progress=r["progress"], jobs=jobs).items() if r[k] != v]
    print(f"{path.name}: 프레임 {len(rows)}개의 누적 수치 대조, 다른 것 {len(bad)}개")
    return bad


if __name__ == "__main__":
    files = [Path(p) for p in sys.argv[1:]] or sorted((ROOT / "renders").glob("*.hud.jsonl")) + sorted((ROOT / "renders").glob("*.stats.jsonl"))
    problems = [b for f in files for b in (check_totals if f.name.endswith(".stats.jsonl") else check)(f)]
    print("\n".join(problems[:20]))
    sys.exit(bool(problems) or not files)
