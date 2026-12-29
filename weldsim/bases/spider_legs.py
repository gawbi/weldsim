"""자석발 스파이더의 다리: 치수, 역기구학, 한 발씩 떼는 게이트 (순수 numpy).

몸통 좌표: x = 앞(팔이 뻗는 쪽), z = 면 바깥. 다리 0 앞왼 / 1 앞오른 / 2 뒤왼 / 3 뒤오른.
다리마다 관절 6개: 요·엉덩이·무릎이 힘을 쓰고, 발목 3축은 약한 힘으로 발바닥을 면과 나란히 두기만 한다.
같은 게이트를 오프라인 이동, Isaac 물리, 타임랩스 재생이 함께 쓴다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..seam import rot_axis
from .base import frame

SIGNS = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]], float)


@dataclass(frozen=True)
class SpiderLegs:
    """치수 [m] (자체 모델, 실물 없음)."""
    hip: tuple = (0.17, 0.18)           # 몸통 중심 → 엉덩이
    home: tuple = (0.36, 0.44)          # 몸통 중심 → 평상시 발
    coxa: float = 0.07
    femur: float = 0.24
    tibia: float = 0.30
    ankle: float = 0.05                 # 발바닥 → 발목 중심
    pad_radius: float = 0.05

    def hips(self) -> np.ndarray:
        return np.column_stack([SIGNS * self.hip, np.zeros(4)])

    def azimuth(self) -> np.ndarray:
        """다리마다 요 0 일 때 뻗는 방향 [rad]."""
        d = SIGNS * (np.array(self.home) - self.hip)
        return np.arctan2(d[:, 1], d[:, 0])

    def ik(self, body: np.ndarray, feet: np.ndarray, normals: np.ndarray) -> np.ndarray:
        """발바닥 점·면 법선(월드, 4×3) → 관절각 4×6 [rad]: 요, 엉덩이, 무릎, 발목(피치, 롤, 요)."""
        v = (feet + normals * self.ankle - body[:3, 3]) @ body[:3, :3] - self.hips()
        yaw = np.arctan2(v[:, 1], v[:, 0]) - self.azimuth()
        rho, z = np.hypot(v[:, 0], v[:, 1]) - self.coxa, v[:, 2]
        d = np.hypot(rho, z)
        if np.any(d > self.femur + self.tibia - 1e-3) or np.any(d < abs(self.tibia - self.femur) + 1e-3):
            raise ValueError(f"다리가 닿지 않음: 엉덩이~발목 {d.round(3)} m")
        up = np.arctan2(z, rho) + np.arccos((self.femur ** 2 + d ** 2 - self.tibia ** 2) / (2 * self.femur * d))
        shin = np.arctan2(z - self.femur * np.sin(up), rho - self.femur * np.cos(up))
        q = np.column_stack([(yaw + np.pi) % (2 * np.pi) - np.pi, -up, up - shin, np.zeros((4, 3))])
        tibia = self.frames(body, q)[:, 2, :3, :3]
        for i, n in enumerate(normals):                         # 발은 몸통과 같은 방향을 보고 면에 나란하다
            R = tibia[i].T @ frame(np.zeros(3), body[:3, 0], n)[:3, :3]             # = Ry(a) Rx(b) Rz(c)
            q[i, 3:] = np.arctan2(R[0, 2], R[2, 2]), np.arcsin(np.clip(-R[1, 2], -1, 1)), np.arctan2(R[1, 0], R[1, 1])
        return q

    def joint_frames(self, i: int) -> list[tuple[np.ndarray, int]]:
        """다리 i 의 관절 6개: (앞 링크에서 본 관절 자세, 도는 축 0=x 1=y 2=z)."""
        def at(x, y=0.0, yaw=0.0):
            T = np.eye(4)
            T[:3, :3], T[:2, 3] = rot_axis([0, 0, 1.0], yaw), (x, y)
            return T
        return [(at(*self.hips()[i, :2], self.azimuth()[i]), 2), (at(self.coxa), 1), (at(self.femur), 1),
                (at(self.tibia), 1), (at(0.0), 0), (at(0.0), 2)]

    def frames(self, body: np.ndarray, q: np.ndarray) -> np.ndarray:
        """관절각 → 링크 자세 (4다리 × [coxa, femur, tibia, 발목1, 발목2, 발], 4×4). 앞 세 링크는 x 가 뻗는 방향."""
        out = np.zeros((4, 6, 4, 4))
        for i in range(4):
            T = body
            for k, (J, ax) in enumerate(self.joint_frames(i)):
                S = np.eye(4)
                S[:3, :3] = rot_axis(np.eye(3)[ax], q[i, k])
                T = T @ J @ S
                out[i, k] = T
        return out

    def stand(self, body: np.ndarray, surface) -> tuple[np.ndarray, np.ndarray]:
        """평상시 자세의 발바닥 점과 법선 (4×3, 4×3)."""
        p = np.column_stack([SIGNS * self.home, np.zeros(4)]) @ body[:3, :3].T + body[:3, 3]
        hit = [surface.project(x) for x in p]
        return np.array([h[0] for h in hit]), np.array([h[1] for h in hit])


def _ease(n: int):
    u = np.linspace(0, 1, n + 1)[1:]
    return u * u * (3 - 2 * u)


class CrawlGait:
    """한 번에 한 발만 뗀다. 떼기 전에 몸통을 그 발 반대쪽으로 옮겨(체중 이동) 남은 세 발이 고르게 버티게 한다.

    walk() 는 제어 주기마다 (몸통 자세, 발바닥 점 4×3, 붙은 발 4) 를 내놓는다.
    contact(i, p) 를 주면 발을 내릴 때마다 불러, 닿았으면 실제 발바닥 점을 받는다 (현장 오차에 적응).
    sealed(i) 를 주면 진공이 찼는지(자석발은 제대로 붙었는지) 확인하고 나서 다음 발로 넘어간다. 아니면 몸통 쪽으로 옮겨 다시 딛는다.
    """
    STRIDE, TURN, LIFT = 0.14, 0.20, 0.05         # 한 주기 이동 [m], 회전 [rad], 발 드는 높이 [m]
    SHIFT = 0.07                                  # 체중 이동 [m] (앞뒤·좌우 각각). 벽에서 이게 없으면 여유가 1 아래로 떨어진다
    SEARCH = 0.07                                 # 계획한 면보다 이만큼 더 내려도 안 닿으면 멈춘다 [m]
    BODY_SPEED = 0.25                             # 몸통 평균 속도 [m/s]
    DOWN = 0.12                                   # 내리는 속도 [m/s]
    SEAL_S, RETRY = 1.0, 0.09                     # 진공을 기다리는 시간 [s], 다시 디딜 때 옮기는 거리 [m] (지름 15 cm 패드가 홈을 벗어나는 거리)

    def __init__(self, legs: SpiderLegs, surface, offset: float, body: np.ndarray, feet: np.ndarray | None = None,
                 dt: float = 1 / 60):
        self.legs, self.surface, self.offset, self.dt = legs, surface, offset, dt
        self.body = body.copy()
        self.feet = legs.stand(body, surface)[0] if feet is None else np.array(feet, float)
        self.on = np.ones(4, bool)
        self.retries: list[tuple] = []                # 안 붙어서 버린 자리 (발, 점)

    @property
    def bias(self) -> float:
        """실제 면이 계획한 면보다 바깥에 있는 양 [m] (딛고 선 발로 잰다)."""
        hit = [self.surface.project(p) for p in self.feet[self.on]]
        return float(np.mean([np.dot(p - h, n) for p, (h, n) in zip(self.feet[self.on], hit)]))

    def joints(self) -> np.ndarray:
        return self.legs.ik(self.body, self.feet, np.array([self.surface.project(p)[1] for p in self.feet]))

    def _state(self):
        return self.body.copy(), self.feet.copy(), self.on.copy()

    def walk(self, goal: np.ndarray, contact=None, sealed=None):
        start = self.body.copy()
        g, n1 = self.surface.project(goal[:3, 3])
        s, n0 = self.surface.project(start[:3, 3])
        x1 = goal[:3, 0] - np.dot(goal[:3, 0], n0) * n0
        turn = float(np.arctan2(np.dot(np.cross(start[:3, 0], x1), n0), np.dot(start[:3, 0], x1)))
        n = int(np.ceil(max(np.linalg.norm(g - s) / self.STRIDE, abs(turn) / self.TURN) - 1e-6))

        def body_at(u):
            p, nrm = self.surface.project(s + u * (g - s))
            x = goal[:3, 0] if u >= 1 else rot_axis(nrm, u * turn) @ start[:3, 0]
            return frame(p + nrm * (self.offset + self.bias), x, nrm)

        for k in range(n):
            nxt = body_at((k + 1) / n)
            for j, i in enumerate((0, 1, 3, 2)):              # 이웃한 발 순서 → 체중 이동이 짧다
                yield from self._glide(self.leaned(body_at((k + j / 4) / n), i))
                yield from self._place(i, self.legs.stand(nxt, self.surface)[0][i], contact, sealed)
        yield from self._glide(body_at(1.0))

    def leaned(self, body: np.ndarray, i: int) -> np.ndarray:
        """발 i 를 떼기 직전의 몸통 자세."""
        out = body.copy()
        out[:3, 3] -= body[:3, :2] @ (SIGNS[i] * self.SHIFT)
        return out

    def _glide(self, b: np.ndarray):
        a = self.body.copy()
        seconds = max(0.3, np.linalg.norm(b[:3, 3] - a[:3, 3]) / self.BODY_SPEED)
        for u in _ease(round(seconds / self.dt)):
            self.body = frame(*((1 - u) * a[:3, k] + u * b[:3, k] for k in (3, 0, 2)))
            yield self._state()

    def _place(self, i: int, target: np.ndarray, contact, sealed):
        inward = -self.RETRY * SIGNS[i]
        for d in ((0, 0), (0, inward[1]), (inward[0], 0), inward):
            spot = self.surface.project(target + self.body[:3, :2] @ np.array(d, float))[0]
            yield from self._step(i, spot, contact)
            for _ in range(round(self.SEAL_S / self.dt)):
                if sealed is None or sealed(i):
                    return
                yield self._state()
            self.retries.append((i, spot))
        raise RuntimeError(f"발 {i} 이 네 자리 모두 붙지 않음 — 나머지 세 발로 버티며 멈춘다")

    def _step(self, i: int, target: np.ndarray, contact):
        n0, n1 = self.surface.project(self.feet[i])[1], self.surface.project(target)[1]
        bias = self.bias
        self.on[i] = False
        p = self.feet[i].copy()
        above = target + n1 * (bias + self.LIFT)
        for u in _ease(round(0.3 / self.dt)):
            self.feet[i] = p + u * self.LIFT * n0
            yield self._state()
        top = self.feet[i].copy()
        for u in _ease(round(0.5 / self.dt)):
            self.feet[i] = top + u * (above - top)
            yield self._state()
        down = 0.0
        while True:
            hit = contact(i, self.feet[i]) if contact else (target + n1 * bias if down >= self.LIFT else None)
            if hit is not None:
                self.feet[i], self.on[i] = hit, True
                break
            down += self.DOWN * self.dt
            if down > self.LIFT + self.SEARCH:
                raise RuntimeError(f"발 {i} 이 면에 닿지 않음 — 계획보다 {self.SEARCH * 1000:.0f} mm 더 내려도 없음")
            self.feet[i] = above - down * n1
            yield self._state()
        for _ in range(round(0.15 / self.dt)):                # 흡착 시간: 자석이 끌어당기는 대로 발 목표를 따라가게 한다
            yield self._state()
            hit = contact(i, self.feet[i]) if contact else None
            if hit is not None:
                self.feet[i] = hit
