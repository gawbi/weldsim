"""5단계: 비파괴 검사 판정.

시뮬레이션에서는 두 갈래로 쓴다.
1) 규칙 기반 판정 (이 모듈) — 결함 목록과 허용 기준으로 합격/불합격
2) 비전 검사 — Isaac Sim Replicator 로 결함 이미지 데이터셋을 만들고 검출 모델을 학습
   (weldsim/isaac/replicator_defects.py)

허용 기준은 예시값이다. 실제로는 적용 규격(KS B ISO 5817, AWS D1.1, ASME IX 등)의
품질 등급 표를 그대로 옮겨 넣는다.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .bead import Bead
from .wps import WPS

DEFAULT_ACCEPTANCE = {
    "crack": 0.0,                 # 허용 안 함
    "lack_of_fusion": 0.0,        # 허용 안 함
    "porosity": 3.0,              # 개별 최대 크기 [mm]
    "undercut": 0.5,
    "excess_reinforcement": 3.0,
    "underfill": 0.5,             # 판 윗면보다 낮은 깊이 [mm]
}


@dataclass
class InspectionResult:
    passed: bool
    reasons: list[str] = field(default_factory=list)
    repair_points: list[np.ndarray] = field(default_factory=list)
    path_rms_mm: float = 0.0
    path_max_mm: float = 0.0
    underfill_mm: float | None = None      # 가장 덜 찬 자리의 깊이 (음수 = 모두 판 위로 올라옴). 틈을 재고 용접했을 때만
    cap_mm: float | None = None            # 가장 높은 덧살


def inspect(bead: Bead, wps: WPS, path_error_mm: np.ndarray,
            acceptance: dict[str, float] | None = None, max_porosity_count_per_m: float = 4.0,
            seam_length_m: float = 1.0) -> InspectionResult:
    acc = {**DEFAULT_ACCEPTANCE, **(acceptance or {})}
    res = InspectionResult(True)
    res.path_rms_mm = float(np.sqrt(np.mean(path_error_mm ** 2))) if len(path_error_mm) else 0.0
    res.path_max_mm = float(np.max(path_error_mm)) if len(path_error_mm) else 0.0

    if res.path_max_mm > 2 * wps.path_tol_mm:
        res.passed = False
        res.reasons.append(f"경로 최대오차 {res.path_max_mm:.2f}mm > 2×허용({wps.path_tol_mm}mm)")

    n_por = 0
    for d in bead.defects:
        limit = acc.get(d.kind, 0.0)
        if d.kind == "porosity":
            n_por += 1
        if d.size_mm > limit:
            res.passed = False
            res.reasons.append(f"{d.kind} {d.size_mm:.1f}mm > 허용 {limit}mm")
            res.repair_points.append(d.position)
    if seam_length_m > 0 and n_por > max_porosity_count_per_m * round(seam_length_m, 3) + 1e-9:    # 길이는 mm 까지만: 원호를 꺾은선으로 본 0.49999 m 때문에 4.0/m 가 초과로 나오지 않게
        res.passed = False
        res.reasons.append(f"기공 개수 {n_por / seam_length_m:.1f}/m > {max_porosity_count_per_m}/m")
        res.repair_points = [d.position for d in bead.defects if d.kind == "porosity" or d.size_mm > acc.get(d.kind, 0.0)]
    return res
