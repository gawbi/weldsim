"""구성 ②: OPTi3 + 바퀴형 AMR. 모델은 뉴로메카 MOBY-RP V3 (바퀴 넷이 각각 방향을 틀어 어느 쪽으로든 간다).

치수·바퀴 자리·무게는 제조사 공개 자료에서 왔다 (assets/moby/SOURCE.md).
용접 중에는 브레이크를 걸어 거의 고정. 정지 위치 오차(로컬라이제이션 오차)가
팔 경로 오차로 이어지므로, 실제로는 용접선 비전(레이저/카메라) 보정이 필요하다.
"""

from __future__ import annotations

import numpy as np

from ..clearance import Column, box_distance
from .base import OPTI3_MASS_KG, OPTI3_REACH_M, MobileBase, frame

MOBY_MOUNT = (0.313, 0.0, 0.5235)      # 팔을 얹는 받침 윗면 (몸통 가운데 바닥 기준) [m]
MOBY_KG, PAYLOAD_KG = 180.0, 40.0      # 팔을 뺀 무게, 가반하중 (카탈로그)
EXTRACTOR_KG = 23.0                    # 뒤쪽에 싣는 휴대형 용접 흄 집진기 (ABICOR BINZEL FES-200 카탈로그)
EXTRACTOR_AT = (-0.320, 0.0, 0.600)    # 집진기 바닥 가운데 (뒤쪽 상판 위)
RISER_KG_M = 12.0                      # 받침대 1 m 의 무게 (알루미늄 관 + 판, 가정값)
BOXES = (((0.0, 0.0, 0.30), (0.45, 0.30, 0.30)), ((0.0, 0.0, 0.065), (0.48, 0.33, 0.035)),                # 덮개, 범퍼 (가운데, 반 크기)
         ((EXTRACTOR_AT[0], 0.0, EXTRACTOR_AT[2] + 0.30), (0.105, 0.25, 0.30)))                              # 집진기 500×210×590 mm


class WheeledAMR(MobileBase):
    name = "amr"

    def __init__(self, floor_z: float = 0.0, loc_sigma_m: float = 0.01, payload_kg: float = PAYLOAD_KG,
                 gear_kg: float = EXTRACTOR_KG, max_speed_m_s: float = 0.5, riser_m: float = 0.0, **kw):
        """riser_m: 팔 밑에 끼우는 받침대 높이 (눈높이의 이음을 용접할 때)."""
        super().__init__(mount_offset=frame([*MOBY_MOUNT[:2], MOBY_MOUNT[2] + riser_m], [1, 0, 0], [0, 0, 1]), **kw)
        self.floor_z = floor_z
        self.loc_sigma_m = loc_sigma_m              # 정지 위치 추정 오차 (1σ, 가정값)
        self.payload_kg = payload_kg
        self.riser_m = riser_m
        self.gear_kg = gear_kg + RISER_KG_M * riser_m      # 팔 말고 같이 싣는 것
        self.max_speed = max_speed_m_s              # 카탈로그 최고 1.0 m/s 의 절반으로 다닌다
        self._loc_err = np.zeros(3)
        self.around: Column | None = None           # 돌아가야 하는 기둥. 팔도 이것을 피한다 (executor)

    def approach_pose(self, seam, standoff_m: float = 0.45, side: float = 1.0):
        """standoff 는 팔 받침에서 이음까지. 팔이 몸통 앞쪽에 있어서 몸통 가운데는 그만큼 더 뒤에 선다."""
        return super().approach_pose(seam, standoff_m + self.mount_offset[0, 3], side)

    def up_vector(self, seam):
        return np.array([0.0, 0.0, 1.0])

    def standing_point(self, seam, guess):
        g = guess.copy(); g[2] = self.floor_z
        return g

    def route(self, start: np.ndarray, target: np.ndarray) -> list[np.ndarray]:
        """들를 자세들. 기둥을 지나가야 하면: 바로 뒤로 물러나고 → 기둥을 마주 본 채 90도씩 옆걸음으로 돌아 → 다가간다."""
        if self.around is None:
            return [target]
        c, clear = np.asarray(self.around.center, float), self.around.keep_m
        a, b = start[:2, 3] - c, target[:2, 3] - c
        u = np.clip(-a @ (b - a) / max((b - a) @ (b - a), 1e-9), 0, 1)
        if np.linalg.norm(a + u * (b - a)) >= min(clear, np.linalg.norm(b)) - 1e-6:
            return [target]
        a0, a1 = np.arctan2(a[1], a[0]), np.arctan2(b[1], b[0])
        turn = (a1 - a0 + np.pi) % (2 * np.pi) - np.pi
        n = max(1, int(np.ceil(abs(turn) / (np.pi / 2) - 1e-6)))
        R = max(clear / np.cos(abs(turn) / n / 2), np.linalg.norm(b))       # 두 자리를 잇는 직선도 clear 만큼 떨어지게
        stops = []
        for k in range(n + 1):
            out = np.array([np.cos(a0 + turn * k / n), np.sin(a0 + turn * k / n), 0.0])
            if k or np.linalg.norm(a) < R - 0.01:
                stops.append(frame([*(c + R * out[:2]), self.floor_z], -out, [0, 0, 1]))
        return [*stops, target]

    def move_to(self, target, dt=0.05):
        path = [p for stop in self.route(self.pose, target) for p in self._drive(stop, dt)]
        # 도착 시 로컬라이제이션 오차 (용접 동안 고정)
        self._loc_err = np.array([*self.rng.normal(0, self.loc_sigma_m, 2), 0.0])
        return path

    def _drive(self, target, dt):
        """곧장 옮겨 가면서 방향도 조금씩 튼다."""
        start = self.pose.copy()
        d, yaw = target[:3, 3] - start[:3, 3], np.arctan2(start[1, 0], start[0, 0])
        turn = (np.arctan2(target[1, 0], target[0, 0]) - yaw + np.pi) % (2 * np.pi) - np.pi
        n = max(2, int(np.linalg.norm(d[:2]) / (self.max_speed * dt)))
        self.pose = target.copy()
        return [frame(start[:3, 3] + u * d, [np.cos(yaw + u * turn), np.sin(yaw + u * turn), 0.0], [0, 0, 1])
                for u in np.linspace(0, 1, n)]

    def true_pose(self, t):
        T = self.pose.copy()
        T[:3, 3] += self._loc_err          # 실제로는 목표에서 조금 어긋나 서 있음
        return T

    def measured_pose(self, t):
        return self.pose                   # 로봇은 목표 위치에 섰다고 믿음

    def gap(self, P, arm):
        """팔 겉면의 점들(팔 베이스 좌표)에서 로봇 자기 몸통·집진기, 그리고 기둥까지 가운데 가장 가까운 거리 [m]."""
        out = P[(np.hypot(P[:, 0], P[:, 1]) > 0.12) | (P[:, 2] > 0.25)] @ self.mount_offset[:3, :3].T + self.mount_offset[:3, 3]      # 받침 구멍에 꽂힌 밑동은 뺀다
        near = min(box_distance(out, *map(np.array, b)).min() for b in BOXES)
        return float(near if self.around is None else min(near, self.around.distance(P @ arm[:3, :3].T + arm[:3, 3]).min()))

    def feasibility(self, seam):
        issues = []
        load = OPTI3_MASS_KG + self.tool_mass_kg + self.gear_kg
        if load > self.payload_kg:
            issues.append(f"AMR 가반하중 초과: {load:.1f} > {self.payload_kg} kg")
        if abs(seam.surface_normal[2]) < 0.5 and seam.points[:, 2].max() > self.mount_offset[2, 3] + OPTI3_REACH_M:
            issues.append("용접선이 팔 도달 높이 초과 — 리프트나 다른 베이스 필요")
        return issues
