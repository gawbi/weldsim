"""구성 ④-2 진공발 스파이더: 자석 대신 진공 패드로 강판에 붙어 걷는다.

9%Ni강 탱크용이다. 9%Ni강은 자석이 닿으면 강하게 자화돼 아크가 쏠리고, 심하면 아크 용접을 할 수 없다
(TWI Job Knowledge 100: "can become easily and very strongly magnetised, making it impossible to weld").
다리와 걷는 법은 자석발과 같다. 다른 점: 패드 둘레가 한 곳이라도 뜨면 힘이 0 이 되고, 진공이 차는 데 시간이 걸린다.
그래서 진공이 찬 것을 확인한 뒤에만 다음 발을 떼고, 안 차면 옆자리로 옮겨 다시 딛는다 (spider_legs.CrawlGait).
발마다 진공 회로가 따로라고 본다. 패드 크기·진공도·질량은 가정값이다.
"""

from __future__ import annotations

import numpy as np

from .spider import MagneticSpider
from .spider_legs import SpiderLegs

PAD_M, VACUUM_PA = 0.075, 60e3                     # 패드 반지름, 진공 -60 kPa → 발 하나 약 1060 N
LIP_M = 0.003                                      # 고무 입술이 메울 수 있는 틈
CLEAR_M = 0.02                                     # 패드와 홈 가장자리 사이에 남길 거리


class VacuumSpider(MagneticSpider):
    name = "vacuum"
    rise_s = 0.15                                  # 진공이 차는 시간 상수
    seal_rays = 36                                 # 패드 둘레에서 틈을 재는 곳의 수

    def __init__(self, **kw):
        super().__init__(**{"body_mass_kg": 33.0, "magnet_force_n": VACUUM_PA * np.pi * PAD_M ** 2,
                            "legs": SpiderLegs(pad_radius=PAD_M), **kw})

    def approach_pose(self, seam, standoff_m: float = 0.45, side: float = 1.0):
        """자석발보다 5 cm 물러선다: 현장 오차가 5 cm 있어도 큰 패드가 홈을 밟지 않는다."""
        return super().approach_pose(seam, standoff_m + 0.05, side)

    def hold(self, gap_m: float) -> float:
        return self.magnet_force_n if gap_m < LIP_M else 0.0

    def feasibility(self, seam):
        # shortcut: 지금 용접할 이음만 피한다. 탱크의 다른 이음 위를 지날 때는 걷다가 진공이 안 차는 것으로 알고 옮겨 딛는다
        issues = super().feasibility(seam)
        feet, _ = self.legs.stand(self.pose, self.surface_at(seam))
        tan = seam.points[-1] - seam.points[0]
        r = feet - seam.points[0]
        edge = np.linalg.norm(r - np.outer(r @ tan, tan) / (tan @ tan), axis=1).min() - PAD_M
        if edge < CLEAR_M:
            issues.append(f"진공 패드와 홈 사이 거리 부족: {edge * 1000:.0f} mm ({CLEAR_M * 1000:.0f} mm 이상 필요)")
        return issues
