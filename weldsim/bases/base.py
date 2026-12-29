"""이동 베이스 공통 인터페이스.

용접 워크플로우는 베이스 종류를 모른다. 베이스는 다음만 책임진다.
  1) 용접 구간이 팔 도달범위에 들어오도록 접근 자세 계산 (approach_pose)
  2) 그 자세까지 이동 (move_to — 오프라인은 운동학, Isaac 에서는 컨트롤러/정책)
  3) 용접 중 실제 자세와 '측정' 자세 제공 (흔들림 + 센서 오차)
  4) 이 위치에서 작업해도 되는지 판정 (feasibility — 가반하중, 자석 흡착 등)

팔(OPTi3)은 베이스의 mount 프레임 위에 붙는다.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ..seam import Seam

OPTI3_MASS_KG = 10.9        # 뉴로메카 OPTi3 카탈로그 값
OPTI3_REACH_M = 0.94


def frame(origin, x_axis, z_axis) -> np.ndarray:
    z = np.asarray(z_axis, float); z /= np.linalg.norm(z)
    x = np.asarray(x_axis, float); x = x - np.dot(x, z) * z; x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([x, np.cross(z, x), z])
    T[:3, 3] = origin
    return T


class MobileBase(ABC):
    name = "base"
    control_dt = 0.05             # 이 베이스에서 필요한 센서·제어 주기 [s]. 흔들리는 베이스일수록 짧아야 한다

    def __init__(self, mount_offset: np.ndarray | None = None, tool_mass_kg: float = 3.0,
                 rng: np.random.Generator | None = None):
        # 베이스 프레임 → 팔 베이스 프레임
        self.mount_offset = np.eye(4) if mount_offset is None else mount_offset
        self.tool_mass_kg = tool_mass_kg          # 토치 + 케이블 + 센서 등
        self.pose = np.eye(4)
        self.rng = rng or np.random.default_rng(0)

    # ---- 접근 ----
    @abstractmethod
    def up_vector(self, seam: Seam) -> np.ndarray:
        """베이스가 서는 면의 위쪽 방향."""

    def standing_point(self, seam: Seam, guess: np.ndarray) -> np.ndarray:
        return guess

    def approach_pose(self, seam: Seam, standoff_m: float = 0.45, side: float = 1.0) -> np.ndarray:
        """구간 중앙에서 용접선 옆으로 standoff 만큼 떨어진 곳에 선다."""
        mid, tan = seam.sample(np.array([seam.length / 2]))
        mid, tan = mid[0], tan[0]
        up = self.up_vector(seam)
        if seam.normals is not None:                  # 배관: 용접할 쪽을 마주 보고 선다
            out = seam.surface_normal - np.dot(seam.surface_normal, up) * up
            out /= np.linalg.norm(out)
            return frame(self.standing_point(seam, mid + standoff_m * out), -out, up)
        tan_p = tan - np.dot(tan, up) * up
        if np.linalg.norm(tan_p) < 1e-6:
            raise ValueError("용접선이 베이스 위쪽 방향과 평행 — 이 베이스로는 접근 불가")
        tan_p /= np.linalg.norm(tan_p)
        lateral = np.cross(up, tan_p)
        guess = mid + side * standoff_m * lateral
        p = self.standing_point(seam, guess)
        # 베이스 x 축이 용접선을 향하게 (팔이 앞쪽으로 뻗음)
        return frame(p, -side * lateral, up)

    def move_to(self, target: np.ndarray, dt: float = 0.05) -> list[np.ndarray]:
        """오프라인 운동학 이동. 기본은 직선 보간. 하위 클래스가 덮어씀."""
        start = self.pose.copy()
        n = max(2, int(np.linalg.norm(target[:3, 3] - start[:3, 3]) / 0.02))
        path = []
        for a in np.linspace(0, 1, n):
            T = target.copy()
            T[:3, 3] = (1 - a) * start[:3, 3] + a * target[:3, 3]
            path.append(T)
        self.pose = target.copy()
        return path

    # ---- 용접 중 ----
    def true_pose(self, t: float) -> np.ndarray:
        return self.pose

    def measured_pose(self, t: float) -> np.ndarray:
        """베이스 위치 추정값 (IMU/로컬라이제이션). 기본은 참값."""
        return self.true_pose(t)

    def arm_base(self, base_pose: np.ndarray) -> np.ndarray:
        return base_pose @ self.mount_offset

    # ---- 판정 ----
    gap = None                    # gap(팔 겉면의 점들, 팔 베이스 자세) → 팔이 피해야 할 것까지의 거리 [m]. 피할 것이 없는 베이스는 None

    def feasibility(self, seam: Seam) -> list[str]:
        return []


class FixedBase(MobileBase):
    """고정 설치 / 레일 캐리지 (구성 ① — 워크플로우 검증용)."""
    name = "fixed"

    def __init__(self, up=(0, 0, 1), floor_z: float = 0.0, **kw):
        super().__init__(**kw)
        self._up = np.asarray(up, float)
        self.floor_z = floor_z

    def up_vector(self, seam):
        return self._up / np.linalg.norm(self._up)

    def standing_point(self, seam, guess):
        g = guess.copy(); g[2] = self.floor_z
        return g
