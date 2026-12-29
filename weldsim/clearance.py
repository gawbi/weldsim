"""팔이 장애물에 닿지 않는지: URDF 의 링크 모양(STL)에서 뽑은 점들과 기둥·로봇 자기 몸통 사이의 거리.

오프라인 운동학에는 충돌이 없고, Isaac 에서도 토치는 충돌 형상이 없고 한 로봇 안의 부품끼리는 부딪히지 않아서 그냥 뚫고 지나간다
→ 움직이기 전에 여기서 본다.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .kinematics import SerialChain


@dataclass(frozen=True)
class Column:
    """바닥에서 곧게 선 각형강관 (계획 위치). 로봇은 이것을 피해 다닌다."""
    center: tuple[float, float]
    side_m: float
    corner_m: float                  # 모서리 바깥 반지름
    keep_m: float                    # 로봇 중심이 지나도 되는 가장 가까운 거리

    def distance(self, P: np.ndarray) -> np.ndarray:
        """점들 (N,3) 에서 기둥 면까지 [m]. 안쪽이면 음수."""
        d = np.abs(P[:, :2] - self.center) - (self.side_m / 2 - self.corner_m)
        return np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(axis=1), 0) - self.corner_m


def box_distance(P: np.ndarray, center, half) -> np.ndarray:
    """점들 (N,3) 에서 축에 맞춘 상자 겉면까지 [m]. 안쪽이면 음수."""
    d = np.abs(P - center) - half
    return np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(axis=1), 0)


class ArmBody:
    """팔 겉면의 점들. 관절값을 주면 팔 베이스 좌표로 돌려준다."""

    def __init__(self, chain: SerialChain, urdf: str | Path, n: int = 150):
        self.chain, self.parts = chain, {}
        rng, urdf = np.random.default_rng(0), Path(urdf)
        for link in ET.parse(urdf).getroot().iter("link"):
            v = link.find("collision") if link.find("collision") is not None else link.find("visual")
            if v is None or v.find("geometry/mesh") is None:
                continue
            o = v.find("origin")
            xyz, rpy = ([float(x) for x in (o.get(k) or "0 0 0").split()] if o is not None else [0.0] * 3 for k in ("xyz", "rpy"))
            self.parts[link.get("name")] = _sample(urdf.parent / v.find("geometry/mesh").get("filename"), n, rng) @ _rpy(rpy).T + xyz

    def points(self, q: np.ndarray, torch: bool = True) -> np.ndarray:
        """(N,3). torch=False: 토치를 뺀 팔 (용접 중에는 토치 끝이 늘 모재 곁에 있다)."""
        T, out = np.eye(4), []
        for name, local in self.chain.link_locals(q):
            T = T @ local
            if name in self.parts and (torch or name != self.chain.joints[-1].child):
                out.append(self.parts[name] @ T[:3, :3].T + T[:3, 3])
        return np.vstack(out)


def _rpy(rpy) -> np.ndarray:
    (cr, cp, cy), (sr, sp, sy) = np.cos(rpy), np.sin(rpy)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])


def read_stl(path: str | Path) -> np.ndarray:
    """이진 STL 의 삼각형들 (N,3,3)."""
    raw = Path(path).read_bytes()
    count = int.from_bytes(raw[80:84], "little")
    return np.frombuffer(raw, np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]), count, 84)["v"].reshape(-1, 3, 3).astype(float)


def _sample(path: Path, n: int, rng) -> np.ndarray:
    """STL 겉면에서 넓이에 맞춰 고른 점 n 개."""
    tri = read_stl(path)
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    t = tri[rng.choice(len(tri), n, p=area / area.sum())]
    u = rng.random((n, 2))
    u = np.where(u.sum(1, keepdims=True) > 1, 1 - u, u)
    return t[:, 0] + u[:, :1] * (t[:, 1] - t[:, 0]) + u[:, 1:] * (t[:, 2] - t[:, 0])
