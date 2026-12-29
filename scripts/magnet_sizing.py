"""자석발 하나에 필요한 힘과 자석 정격을 거꾸로 셈한다 (T27 정역학 그대로, 안전율 2).

    python3 scripts/magnet_sizing.py            # → logs/magnet_sizing.json (몇 초)

1. 면마다 (벽, 천장, 고로 철피 R 6 m, 열풍로 R 4.6 m) 정지(네 발, 용접 자세)와 보행(한 발 뗌) 중 나쁜 쪽이 여유 1 이 되는 가장 작은 '디딘 발의 힘'
2. 그 힘이 프라이머 두께와 곡률로 줄어든 뒤에도 나오려면 필요한 정격 (틈 없는 맨 강판의 힘)
3. 마찰계수에 따라 벽에서 필요한 힘이 어떻게 바뀌는가
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from weldsim.bases.spider import MagneticSpider  # noqa: E402
from weldsim.seam import Seam  # noqa: E402
from weldsim.surface import ShellSurface  # noqa: E402

CONE = ShellSurface(np.zeros(2), 6.0, 1.2, -0.12)                       # tests/test_core.py 와 같은 고로 철피
STOVE = ShellSurface(np.zeros(2), 4.6)                                   # 열풍로 (단지에서 가장 휜 철피)
CASES = {
    "벽": (Seam(np.array([[0, 0, 1.2], [0, 0, 1.7]]), [1, 0, 0]), None),
    "천장": (Seam(np.array([[0, -0.25, 2.5], [0, 0.25, 2.5]]), [0, 0, -1]), None),
    "고로 철피 R6": (Seam(np.array([[6.0, 0, 1.2], [5.94, 0, 1.7]]), [1, 0, 0.12]), CONE),
    "열풍로 R4.6": (Seam(np.array([[4.6, 0, 1.2], [4.6, 0, 1.7]]), [1, 0, 0]), STOVE),
}
COATS_UM = (0, 20, 40, 75)


def margins(seam, surface, force: float, friction: float = 0.4) -> dict:
    sp = MagneticSpider(surface=surface, magnet_force_n=force, friction=friction)
    sp.move_to(sp.approach_pose(seam))
    return sp.worst_adhesion(sp.pose, sp.surface_at(seam)), sp


def need(seam, surface, friction: float = 0.4) -> tuple[float, str]:
    """여유가 1 이 되는 가장 작은 디딘 발의 힘 [N] 과 그때 모자란 쪽 (떨어짐/미끄러짐, 정지/보행)."""
    lo, hi = 10.0, 5000.0
    for _ in range(40):
        mid = (lo + hi) / 2
        r, _ = margins(seam, surface, mid, friction)
        lo, hi = (lo, mid) if all(v["ok"] for v in r.values()) else (mid, hi)
    r, _ = margins(seam, surface, hi * 0.999, friction)
    worst = min(((k, kind, v[f"{kind}_margin"]) for k, v in r.items() for kind in ("pull", "slip")), key=lambda x: x[2])
    return hi, f"{worst[0]} {'떨어짐' if worst[1] == 'pull' else '미끄러짐'}"


def keep_ratio(seam, surface, coat_um: float) -> float:
    """정격 1 N 인 자석이 이 면에서 디딘 발마다 내는 힘 (프라이머 + 발바닥이 휜 면에서 뜨는 몫)."""
    _, sp = margins(seam, surface, 800.0)
    sp.rated_n, sp.coat_m = 1.0, coat_um * 1e-6
    feet, normals = sp.legs.stand(sp.pose, sp.surface_at(seam))
    return float(min(sp.grip(f, n) for f, n in zip(feet, normals)))


def unshifted(seam, surface) -> dict:
    """800 N 에서, 발을 떼기 전에 몸통을 옮기지 않았다면 (설계 변경 전) 보행 여유."""
    _, sp = margins(seam, surface, 800.0)
    feet, normals = sp.legs.stand(sp.pose, sp.surface_at(seam))
    walk = [sp.adhesion_check(sp.pose, np.delete(feet, i, 0), np.delete(normals, i, 0)) for i in range(4)]
    r = min(walk, key=lambda r: min(r["pull_margin"], r["slip_margin"]))
    return {m: round(r[f"{m}_margin"], 2) for m in ("pull", "slip")}


def main() -> dict:
    out = {"safety_factor": 2.0, "friction": 0.4, "body_kg": 30.0, "arm_tool_kg": 13.9, "cases": {}}
    for name, (seam, surface) in CASES.items():
        f, why = need(seam, surface)
        keep = {c: keep_ratio(seam, surface, c) for c in COATS_UM}
        out["cases"][name] = {"need_n": round(f, 1), "governed_by": why,
                              "keep_ratio": {f"{c}um": round(k, 3) for c, k in keep.items()},
                              "rated_need_n": {f"{c}um": round(f / k, 0) for c, k in keep.items()},
                              "margin_at_800n": {k: {m: round(v[f"{m}_margin"], 2) for m in ("pull", "slip")} for k, v in margins(seam, surface, 800.0)[0].items()},
                              "walk_margin_at_800n_without_body_shift": unshifted(seam, surface)}
        print(name, out["cases"][name])
    wall = CASES["벽"]
    out["wall_need_by_friction"] = {str(mu): round(need(*wall, friction=mu)[0], 1) for mu in (0.3, 0.4, 0.5, 0.6)}
    out["stove_rated_ok_up_to_um"] = max(c for c in range(0, 76) if out["cases"]["열풍로 R4.6"]["need_n"] / keep_ratio(*CASES["열풍로 R4.6"], c) <= 1200.0)
    print("벽, 마찰계수별", out["wall_need_by_friction"])
    out["rated_need_by_coat_um"] = {name: {str(c): round(out["cases"][name]["need_n"] / keep_ratio(*CASES[name], c)) for c in range(0, 61, 10)} for name in CASES}   # 발표 자료의 선 그래프
    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "logs" / "magnet_sizing.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out


if __name__ == "__main__":
    main()
