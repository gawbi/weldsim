"""용접 대상 목록: 현장 생성기의 이음을 작업 지시에서 쓰는 구역 이름('고로 2구역')으로 묶고, 맡을 로봇을 정한다.

구역 나누기·재질은 이 가상 현장의 설정값이다 (실제 제철소 자료가 아니다).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ..bases import MagneticSpider, MobileBase, Quadruped, VacuumSpider, WheeledAMR
from ..seam import Seam
from ..workflow import WorkflowConfig, blocking
from .builder import Site, SiteSeam
from .plant import build_site

# 고로 본체의 구역, 아래부터. 값 = 강판 단 번호의 끝 (plant.blast_furnace 의 prof 와 같은 순서)
# 보쉬는 위로 벌어지는 경사면이라 자석발이 걸을 때 미끄럼 여유가 모자란다 → 로봇 작업 구역 번호를 주지 않는다 (이음마다의 판정은 blocked)
BF_AREAS = [("고로 1구역", "노상", 3), ("고로 보쉬", "경사부", 5), ("고로 2구역", "노복", 7), ("고로 3구역", "샤프트", 17), ("고로 4구역", "노구", 19)]
KIND = {"1G": "바닥 맞댐 이음", "2G": "수평(원주) 이음", "3G": "수직(세로) 이음"}
THICKNESS_MM = 12.0                                    # 모든 이음의 홈 깊이 (지금 시뮬레이션이 다루는 홈)


def area_of(name: str) -> str:
    """이음 번호 → 구역 이름."""
    m = re.match(r"([A-Z]+?)(\d*)_[A-Z]*(\d*)", name)
    kind, idx, course = m.groups()
    if kind == "BF":
        return next(a for a, _, end in BF_AREAS if int(course) < end)
    return {"HS": f"열풍로 {int(idx or 0) + 1}호기", "TK": f"연료탱크 {int(idx or 0) + 1}호기",
            "STL": "제강 공장동 데크", "RACK": "파이프랙 통로"}[kind]


def base_metal(name: str) -> str:
    return "9%Ni" if name.startswith("TK") else "SM490"


def base_kind(name: str) -> str:
    """9%Ni 탱크는 자화를 피하려고 자석발 대신 진공발을 쓴다 (bases/vacuum.py)."""
    return "quadruped" if name.startswith("RACK") else "amr" if name.startswith("STL") else "vacuum" if base_metal(name) == "9%Ni" else "spider"


def make_base(kind: str, s: SiteSeam, rng) -> MobileBase:
    """그 이음 앞에 설 이동 베이스."""
    floor = float(s.seam.points[:, 2].min())
    return {"spider": lambda: MagneticSpider(rng=rng, surface=s.surface),
            "vacuum": lambda: VacuumSpider(rng=rng, surface=s.surface),
            "amr": lambda: WheeledAMR(floor_z=floor, rng=rng),
            "quadruped": lambda: Quadruped(floor_z=floor + 0.012, rng=rng)}[kind]()


_blocked: dict[tuple, str | None] = {}


def blocked(s: SiteSeam) -> str | None:
    """그 이음 앞에 로봇이 설 수 없는 이유 (실제 판정을 돌려 본다). 설 수 있으면 None.

    같은 단의 이음은 세로축 둘레로 돌린 같은 모양이라 단마다 한 번만 계산한다."""
    f = s.surface
    key = (base_kind(s.name), s.position, *(() if f is None else (f.r0, f.z0, f.slope)))
    if key not in _blocked:
        base = make_base(key[0], s, np.random.default_rng(0))
        base.move_to(base.approach_pose(s.seam, WorkflowConfig.standoff_m))
        _blocked[key] = next(iter(blocking(base.feasibility(s.seam))), None)
    return _blocked[key]


@dataclass
class Job:
    """도구가 여는 작업 하나. make_executor(wps): WPS 의 홈 모양을 알아야 센서를 만들 수 있어 나중에 부른다."""
    seam: Seam
    base: MobileBase
    make_executor: Callable
    site_error: np.ndarray | None = None
    info: dict = field(default_factory=dict)           # seam_id, area, base_metal, position, thickness_mm


class SiteTargets:
    """진척 progress 시점에 용접할 수 있는 이음들."""

    def __init__(self, progress: float = 0.25, seed: int = 0, site: Site | None = None):
        self.site, self.progress, self.seed = site or build_site(seed), progress, seed
        self.ready = {s.name: s for s in self.site.at(progress).seams}

    def info(self, s: SiteSeam) -> dict:
        return {"seam_id": s.name, "area": area_of(s.name), "position": s.position, "base_metal": base_metal(s.name),
                "thickness_mm": THICKNESS_MM, "length_mm": round(s.seam.length * 1000), "robot": base_kind(s.name)}

    def areas(self) -> list[str]:
        return list(dict.fromkeys(area_of(s.name) for s in self.site.seams))

    def list(self, area: str, position: str | None = None) -> list[dict]:
        return [i for s in self.ready.values() if (i := self.info(s))["area"] == area and position in (None, i["position"])]

    def open(self, seam_id: str) -> Job:
        """지금 용접할 수 있는 이음만 연다 (없으면 KeyError)."""
        return self.job(self.ready[seam_id])

    def job(self, s: SiteSeam) -> Job:
        from ..executor import KinematicExecutor
        from ..robot import Q_HOME, load_chain
        from ..sensor import make_tracker
        rng = np.random.default_rng([self.seed, *s.name.encode()])
        return Job(s.seam, make_base(base_kind(s.name), s, rng),
                   lambda wps: KinematicExecutor(load_chain(), Q_HOME, make_tracker(s.real, wps, rng)), s.as_built, self.info(s))
