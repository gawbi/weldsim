"""용접 흄(연기)과 그것을 빨아들이는 호스의 모양 (보기용, 순수 Python).

  Hose    집진기에서 팔꿈치를 거쳐 토치 흡입구까지 늘어진 호스. 길이는 그대로이고 팔·로봇 몸통을 뚫지 않는다
  Plume   아크에서 피어오르는 연기 덩이들. 따뜻해서 위로 오르고, 흡입구가 켜져 있으면 그쪽으로 끌려가 사라진다

연기는 실제 흄 발생량이나 포집률을 계산하지 않는다. 화면의 연기로 "몇 % 를 잡는다"고 말하지 않는다.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

FLOW_M3S = 120 / 3600          # 흡입구가 빨아들이는 양 [m³/s] (가정값. 집진기 카탈로그 최대는 200 m³/h)
RISE = 0.35                    # 아크에서 데워진 연기가 오르는 속도 [m/s] (가정값)


class Hose:
    """점들을 이은 줄. 양 끝은 두 점씩 붙잡아 방향까지 정하고, 가운데 한 점은 팔꿈치 고리에 걸린다."""

    R, STEP = 0.019, 0.030        # 바깥 반지름, 점 사이 [m]

    def __init__(self, first_m: float, second_m: float, bend_m: float = 0.10):
        """first_m: 집진기~팔꿈치, second_m: 팔꿈치~토치의 호스 길이. bend_m: 이보다 좁게 꺾이지 않는다."""
        self.k = round(first_m / self.STEP)
        self.n = self.k + round(second_m / self.STEP) + 1
        self.reach = 2 * self.STEP * np.cos(self.STEP / bend_m / 2)
        self.p = None

    def settle(self, start, clip, end, body: np.ndarray, boxes=(), steps: int = 12) -> np.ndarray:
        """start, end: (자리, 나가는 방향). body: 피할 점들 (팔 겉면). boxes: 피할 상자들 (상자 자세, 반 크기). 반환: 호스 가운데 선 (N,3)."""
        fixed = {0: start[0], 1: start[0] + self.STEP * start[1], self.k: clip,
                 self.n - 1: end[0], self.n - 2: end[0] + self.STEP * end[1]}
        at, to = list(fixed), np.array(list(fixed.values()))
        if self.p is None:                                 # 처음: 위로 둥글게 띄워 놓고 내려앉힌다
            u = np.linspace(0, 1, self.k + 1)[:, None], np.linspace(0, 1, self.n - self.k)[1:, None]
            self.p = np.vstack([a + (b - a) * v + [0, 0, 0.25] * np.sin(np.pi * v) for v, a, b in zip(u, (start[0], clip), (clip, end[0]))])
            self.old, steps = self.p.copy(), 300
        tree, gap = cKDTree(body), self.R + 0.012
        for _ in range(steps):
            self.p, self.old = self.p + 0.90 * np.clip(self.p - self.old, -0.02, 0.02) - [0, 0, 0.0012], self.p.copy()
            for _ in range(25):
                for j in (0, 1):                           # 이웃한 점 사이의 길이
                    self._hold(j, 1, self.STEP, both=True)
                for j in (0, 1):                           # 한 칸 건너 점이 너무 가까우면 = 너무 꺾이면 편다
                    self._hold(j, 2, self.reach, both=False)
                self.p[at] = to
            d, i = tree.query(self.p)
            near = d < gap
            self.p[near] += (self.p[near] - body[i[near]]) / np.maximum(d[near, None], 1e-6) * (gap - d[near])[:, None]
            for T, half in boxes:
                q = (self.p - T[:3, 3]) @ T[:3, :3]
                deep = np.asarray(half) + self.R - np.abs(q)
                for k in np.flatnonzero(deep.min(axis=1) > 0):
                    a = int(np.argmin(deep[k]))
                    self.p[k] += T[:3, a] * np.copysign(deep[k, a], q[k, a])
            self.p[at] = to
        return self.p

    def _hold(self, j: int, gap: int, length: float, both: bool):
        for s in range(j * gap, (j + 1) * gap):            # 서로 겹치지 않는 쌍끼리 한꺼번에
            a = np.arange(s, self.n - gap, 2 * gap)
            v = self.p[a + gap] - self.p[a]
            d = np.linalg.norm(v, axis=1)
            k = (1 - length / np.maximum(d, 1e-9)) / 2
            v *= (k if both else np.minimum(k, 0))[:, None]
            self.p[a] += v
            self.p[a + gap] -= v


def tube(line: np.ndarray, r: float, pitch: float = 0.011, sides: int = 28) -> np.ndarray:
    """주름 호스의 겉면 점들 (고리, sides, 3). 고리 수는 line 의 점 수로 정해져 늘 같다."""
    from scipy.interpolate import CubicSpline
    s = np.linspace(0, 1, len(line))
    u = np.linspace(0, 1, 2 * round(Hose.STEP * (len(line) - 1) / pitch) + 1)
    curve = CubicSpline(s, line)
    c, t = curve(u), curve(u, 1)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    side = np.zeros_like(c)
    v = np.cross(t[0], [0.31, 0.95, 0.02])
    for i, ti in enumerate(t):                             # 꼬이지 않게 앞 고리의 방향을 이어받는다
        v = v - (v @ ti) * ti
        v /= np.linalg.norm(v)
        side[i] = v
    up = np.cross(t, side)
    a = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    radius = np.where(np.arange(len(u)) % 2, r, 0.86 * r)[:, None, None]
    return c[:, None] + radius * (np.cos(a)[None, :, None] * side[:, None] + np.sin(a)[None, :, None] * up[:, None])


class Plume:
    """연기 덩이들의 자리·크기·짙기."""

    def __init__(self, seed: int = 0, rate_hz: float = 70.0, life_s: float = 2.6):
        self.rng, self.rate, self.life = np.random.default_rng(seed), rate_hz, life_s
        self.p, self.v, self.age = np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0)
        self.look, self.mass = np.zeros(0, int), np.zeros(0)       # 무늬 번호, 덩이마다의 짙기
        self.caught = self.made = 0

    def step(self, dt: float, source=None, mouth=None, mass: float = 1.0):
        """source: 연기가 나오는 점 (None 이면 안 나온다). mouth: 켜진 흡입구의 자리 (None 이면 흡입 없음)."""
        v = np.array([0, 0, RISE]) * np.exp(-self.age / 1.6)[:, None]
        self.v += (v - self.v) * min(1.0, 6 * dt) + self.rng.normal(0, 0.45 * np.sqrt(dt), self.v.shape)
        flow = np.zeros_like(self.p)
        if mouth is not None and len(self.p):              # 흡입구로 모여드는 흐름: 거리의 제곱에 반비례
            d = mouth - self.p
            r = np.linalg.norm(d, axis=1)
            flow = d / np.maximum(r, 1e-6)[:, None] * np.minimum(FLOW_M3S / (4 * np.pi * np.maximum(r, 1e-3) ** 2), r / dt)[:, None]
        self.p = self.p + (self.v + flow) * dt
        self.age = self.age + dt
        gone = np.zeros(len(self.p), bool) if mouth is None else np.linalg.norm(self.p - mouth, axis=1) < 0.018
        self.caught += int(gone.sum())
        keep = ~gone & (self.age < self.life)
        self.p, self.v, self.age, self.look, self.mass = (x[keep] for x in (self.p, self.v, self.age, self.look, self.mass))
        if source is not None:
            k = self.rng.poisson(self.rate * dt)
            self.made += k
            self.p = np.vstack([self.p, source + self.rng.normal(0, 0.003, (k, 3))])
            self.v = np.vstack([self.v, self.rng.normal(0, 0.05, (k, 3)) + [0, 0, RISE * 0.5]])
            self.age, self.mass = np.append(self.age, np.zeros(k)), np.append(self.mass, np.full(k, mass))
            self.look = np.append(self.look, self.rng.integers(0, 4, k))

    def size(self) -> np.ndarray:
        """덩이 반지름 [m]. 퍼지며 커진다."""
        return 0.007 + 0.060 * (self.age / self.life) ** 0.8

    def density(self) -> np.ndarray:
        """짙기 0~1. 퍼진 만큼 옅어지고 끝에서 사라진다."""
        a = self.age / self.life
        return self.mass * np.minimum(1.0, self.age / 0.04) * (0.007 / self.size()) ** 0.75 * (1 - a) ** 0.7
