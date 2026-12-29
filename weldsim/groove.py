"""V형 홈 단면: 채움 높이와 표면 모양 [mm].

약속: 홈이 있는 이음에서 Seam.points 는 홈의 **바닥선(루트)** 이고, 판재 윗면은 법선 방향으로 depth 위다.
단면 좌표는 (y = 용접선에서 옆으로, 높이 = 루트에서 법선 방향).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class VGroove:
    depth_mm: float
    angle_deg: float          # 개선각 (양쪽 합)
    gap_mm: float = 0.0       # 루트 간격: 두 판의 바닥 모서리 사이. 바닥에는 받침(세라믹)을 댄 것으로 본다. 자리마다의 배열이어도 된다

    @property
    def _tan(self) -> float:
        return float(np.tan(np.radians(self.angle_deg / 2)))

    @property
    def area_mm2(self) -> float:
        return self.area_to(self.depth_mm)

    def area_to(self, level_mm):
        """바닥에서 높이 level 까지의 단면적."""
        return level_mm * (level_mm * self._tan + self.gap_mm)

    def width(self, level_mm: float) -> float:
        """높이 level 에서 홈 폭."""
        return 2 * level_mm * self._tan + self.gap_mm

    def fill_level(self, area_mm2: float) -> float:
        """용착 단면적이 홈을 채우는 높이. 홈이 넘치면 초과분은 윗면 폭 위로 쌓인다(덧살)."""
        inside = (np.sqrt(self.gap_mm ** 2 + 4 * self._tan * np.asarray(area_mm2)) - self.gap_mm) / (2 * self._tan)
        out = np.where(area_mm2 <= self.area_mm2, inside, self.depth_mm + (area_mm2 - self.area_mm2) / self.width(self.depth_mm))
        return out if out.ndim else float(out)

    def height(self, y_mm) -> np.ndarray:
        """빈 홈의 단면: 옆 위치 y 에서 모재 표면 높이."""
        return np.clip((np.abs(y_mm) - self.gap_mm / 2) / self._tan, 0.0, self.depth_mm)


def groove_of(wps, s_mm=None) -> VGroove | None:
    """WPS 의 joint 표기에서 홈을 읽는다. 'butt_V60' → 60도 V홈, 그 밖(필릿 등)은 None.

    루트 간격은 잰 값(wps.gap_mm)의 용접선 위치 s_mm 자리 값이다. s_mm 이 없으면 평균, 재지 않았으면 도면값 0."""
    m = re.fullmatch(r"butt_V(\d+)", wps.joint)
    if not m:
        return None
    gap = 0.0 if wps.gap_mm is None else float(np.mean(wps.gap_mm[1])) if s_mm is None else np.interp(s_mm, *wps.gap_mm)
    return VGroove(wps.thickness_mm, float(m.group(1)) if getattr(wps, "bevel_deg", None) is None else float(wps.bevel_deg), gap)
