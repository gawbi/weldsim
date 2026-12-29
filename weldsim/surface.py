"""자석발이 딛는 면. project(p) → (면 위 가장 가까운 점, 바깥 법선)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PlaneSurface:
    point: np.ndarray
    normal: np.ndarray

    def project(self, p):
        n = np.asarray(self.normal, float) / np.linalg.norm(self.normal)
        p = np.asarray(p, float)
        return p - np.dot(p - self.point, n) * n, n


@dataclass
class ShellSurface:
    """세로축 원통·원뿔 철피의 바깥면 (고로·탱크). 반지름 = r0 + slope·(z − z0)."""
    axis_xy: np.ndarray
    r0: float
    z0: float = 0.0
    slope: float = 0.0

    def project(self, p):
        p = np.asarray(p, float)
        d = p[:2] - self.axis_xy
        rho = np.linalg.norm(d)
        if rho < 1e-9:
            raise ValueError("축 위의 점은 철피에 투영할 수 없음")
        k = 1.0 / np.hypot(1.0, self.slope)
        n = np.array([*(d / rho * k), -self.slope * k])
        return p - (rho - self.r0 - self.slope * (p[2] - self.z0)) * k * n, n
