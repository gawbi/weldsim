"""부재 목록과 용접선 목록 (순수 numpy). USD 로 굽는 일은 usd.py 가 한다.

부재는 세 종류뿐이다: 상자(box), 두 점을 잇는 원기둥(rod), 휜 강판(panel).
모두 t_on(세워지는 진척, 0~1)을 갖는다 → progress 로 거르면 그 시점의 현장이 된다.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..seam import Seam, site_shift

# 이름 → (색, 금속성, 거칠기)
MATERIALS = {
    "concrete": ((0.42, 0.41, 0.39), 0.0, 0.85),
    "ground": ((0.17, 0.155, 0.14), 0.0, 0.95),
    "asphalt": ((0.055, 0.055, 0.06), 0.0, 0.8),
    "steel": ((0.21, 0.22, 0.24), 0.65, 0.45),
    "shell": ((0.215, 0.22, 0.23), 0.65, 0.42),
    "primer": ((0.30, 0.10, 0.065), 0.1, 0.6),
    "galva": ((0.48, 0.50, 0.52), 0.8, 0.4),
    "yellow": ((0.72, 0.48, 0.03), 0.1, 0.5),
    "cladding": ((0.36, 0.42, 0.47), 0.3, 0.5),
    "roof": ((0.20, 0.26, 0.31), 0.3, 0.5),
    "ore": ((0.20, 0.085, 0.05), 0.0, 0.95),
    "coal": ((0.025, 0.025, 0.028), 0.0, 0.8),
    "pipe": ((0.45, 0.46, 0.47), 0.6, 0.4),
    "pipe_red": ((0.45, 0.07, 0.04), 0.2, 0.45),
    "pipe_blue": ((0.06, 0.18, 0.40), 0.2, 0.45),
}


@dataclass
class SiteSeam:
    """현장의 이음 하나. seam = BIM(계획), as_built @ seam = 실제 위치."""
    name: str
    zone: str
    position: str                  # 1G 아래보기 / 2G 수평 / 3G 수직 / 4G 위보기
    seam: Seam
    ready: float                   # 이 진척부터 용접할 수 있다 (양쪽 부재가 섰다)
    done: float                    # 이 진척이면 끝나 있다
    as_built: np.ndarray = field(default_factory=lambda: np.eye(4))
    surface: object = None         # 자석발이 딛을 곡면 (surface.ShellSurface). None = 용접선을 지나는 평면

    @property
    def real(self) -> Seam:
        return self.seam.transformed(self.as_built)


@dataclass
class Structure:
    """한 시점의 현장. 배열은 부재별 한 줄."""
    box_T: np.ndarray; box_size: np.ndarray; box_mat: np.ndarray
    rod_T: np.ndarray; rod_size: np.ndarray; rod_mat: np.ndarray      # size = (반지름, 길이)
    panels: list[dict]
    seams: list[SiteSeam]          # 지금 용접할 이음
    done: list[SiteSeam]           # 이미 끝난 이음


class Site:
    def __init__(self, seed: int = 0):
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self._box: list = []
        self._rod: list = []
        self.panels: list[dict] = []
        self.seams: list[SiteSeam] = []

    # ---- 부재 ----
    def box(self, center, size, mat: str, t_on: float, R: np.ndarray | None = None):
        T = np.eye(4)
        T[:3, 3] = center
        if R is not None:
            T[:3, :3] = R
        self._box.append((T, np.asarray(size, float), mat, float(t_on)))

    def rod(self, p0, p1, radius: float, mat: str, t_on: float):
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        L = np.linalg.norm(p1 - p0)
        T = np.eye(4)
        T[:3, :3] = _z_to((p1 - p0) / L)
        T[:3, 3] = (p0 + p1) / 2
        self._rod.append((T, np.array([radius, L]), mat, float(t_on)))

    def beam(self, p0, p1, h: float, w: float, mat: str, t_on: float, up=(0, 0, 1)):
        """H형강: 플랜지 2 + 웨브 1."""
        p0, p1, up = np.asarray(p0, float), np.asarray(p1, float), np.asarray(up, float)
        x = p1 - p0
        L = np.linalg.norm(x); x /= L
        if abs(np.dot(up, x)) > 0.99:
            up = np.array([0, 1.0, 0])
        z = up - np.dot(up, x) * x; z /= np.linalg.norm(z)
        R = np.column_stack([x, np.cross(z, x), z])
        c, tf = (p0 + p1) / 2, 0.07 * h
        self.box(c + z * (h - tf) / 2, (L, w, tf), mat, t_on, R)
        self.box(c - z * (h - tf) / 2, (L, w, tf), mat, t_on, R)
        self.box(c, (L, 0.06 * w + 0.005, h - 2 * tf), mat, t_on, R)

    def panel(self, axis_xy, z0, z1, r0, r1, a0, a1, thick: float, mat: str, t_on: float, name: str = ""):
        """축 둘레로 휜 강판 (아래 반지름 r0 → 위 반지름 r1, 각도 a0~a1 [rad]). 반지름은 바깥면 기준."""
        self.panels.append(dict(axis=np.asarray(axis_xy, float), z0=z0, z1=z1, r0=r0, r1=r1, a0=a0, a1=a1,
                                thick=thick, mat=mat, t_on=float(t_on), name=name))

    # ---- 용접선 ----
    def seam(self, name, zone, position, points, normal, ready, done, err_m: float = 0.05, yaw_rad: float = np.radians(1),
             surface=None):
        s = Seam(np.asarray(points, float), normal)
        e = self.rng.uniform(-1, 1, 3) * [err_m, err_m, yaw_rad]
        self.seams.append(SiteSeam(name, zone, position, s, float(ready), float(done), site_shift(s, *e), surface))

    # ---- 시점 ----
    def at(self, progress: float) -> Structure:
        def pick(rows, k):
            on = [r for r in rows if r[3] <= progress]
            if not on:
                return np.zeros((0, 4, 4)), np.zeros((0, k)), np.zeros(0, dtype="U16")
            return np.array([r[0] for r in on]), np.array([r[1] for r in on]), np.array([r[2] for r in on])
        return Structure(*pick(self._box, 3), *pick(self._rod, 2),
                         panels=[p for p in self.panels if p["t_on"] <= progress],
                         seams=[s for s in self.seams if s.ready <= progress < s.done],
                         done=[s for s in self.seams if s.done <= progress])


def _z_to(d: np.ndarray) -> np.ndarray:
    ref = np.array([1.0, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 1.0, 0])
    x = ref - np.dot(ref, d) * d
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(d, x), d])


def shell_point(axis_xy, z, r, a) -> np.ndarray:
    return np.array([axis_xy[0] + r * np.cos(a), axis_xy[1] + r * np.sin(a), z])


def schedule(n: int, t0: float, t1: float) -> np.ndarray:
    """n 개 단계를 t0~t1 에 고르게 (마지막 단계의 시작이 t1 보다 앞서게)."""
    return t0 + (t1 - t0) * np.arange(n) / max(n, 1)
