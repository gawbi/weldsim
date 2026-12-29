"""로봇 편성: 일정(ready~done)이 있는 이음들을 로봇에게 차례로 맡긴다. 멀리서 보는 컷의 로봇·아크 위치가 여기서 나온다.

이음 하나에 로봇 한 대. 앞의 일을 끝낸 로봇 중 가장 가까운 로봇이 다음 이음으로 간다 (구조물을 옮겨 다니지 않는다).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..workflow import WorkflowConfig
from .builder import Site, SiteSeam
from .targets import base_kind, blocked, make_base

MOVE = 0.3                     # 이음 하나에 쓰는 기간 중 다음 자리로 옮기는 몫


def weldable(s: SiteSeam) -> bool:
    """로봇이 맡는 이음인가. 로봇이 설 수 없는 면(고로 보쉬)은 사람이 판단할 때까지 비워 둔다."""
    return blocked(s) is None


@dataclass
class Robot:
    kind: str
    structure: str
    jobs: list[SiteSeam] = field(default_factory=list)
    poses: list[np.ndarray] = field(default_factory=list)        # 이음마다 몸통 자세

    def at(self, p: float) -> tuple[np.ndarray | None, SiteSeam | None]:
        """진척 p 의 (몸통 자세, 용접 중인 이음). 아직 오지 않았거나 일이 끝났으면 (None, None)."""
        if not self.jobs[0].ready <= p < self.jobs[-1].done:
            return None, None
        i = max(k for k, s in enumerate(self.jobs) if s.ready <= p)
        s, span = self.jobs[i], (self.jobs[i].done - self.jobs[i].ready) * MOVE
        if i + 1 < len(self.jobs) and p > (t0 := self.jobs[i + 1].ready - span):
            u = (p - t0) / span
            return self._between(i, u * u * (3 - 2 * u)), None
        return self.poses[i], s if p < s.done - span else None

    def _between(self, i: int, u: float) -> np.ndarray:
        A, B = self.poses[i], self.poses[i + 1]
        axis = getattr(self.jobs[i].surface, "axis_xy", None)
        T = B.copy()
        if axis is None:
            T[:3, 3] = (1 - u) * A[:3, 3] + u * B[:3, 3]
            return T
        polar = lambda M: (np.hypot(*(M[:2, 3] - axis)), np.arctan2(*(M[:2, 3] - axis)[::-1]))      # noqa: E731
        (ra, aa), (rb, ab) = polar(A), polar(B)                  # 철피를 따라 돈다
        turn = (ab - aa + np.pi) % (2 * np.pi) - np.pi
        r, a = (1 - u) * ra + u * rb, aa + u * turn
        c, s = np.cos(a - ab), np.sin(a - ab)
        T[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]) @ B[:3, :3]
        T[:3, 3] = (*(axis + r * np.array([np.cos(a), np.sin(a)])), (1 - u) * A[2, 3] + u * B[2, 3])
        return T


def crew(site: Site, only: str = "") -> list[Robot]:
    """only: 이음 번호가 이 글자로 시작하는 것만."""
    robots: list[Robot] = []
    rng = np.random.default_rng(0)
    for s in sorted((s for s in site.seams if s.name.startswith(only) and weldable(s)), key=lambda s: s.ready):
        kind, structure = base_kind(s.name), s.name.split("_")[0]
        T = make_base(kind, s, rng).approach_pose(s.seam, WorkflowConfig.standoff_m)
        free = [r for r in robots if r.structure == structure and r.jobs[-1].done <= s.ready]
        r = min(free, key=lambda r: np.linalg.norm(r.poses[-1][:3, 3] - T[:3, 3]), default=None)
        if r is None:
            r = Robot(kind, structure)
            robots.append(r)
        r.jobs.append(s)
        r.poses.append(T)
    return robots
