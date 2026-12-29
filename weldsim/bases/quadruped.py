"""구성 ③: OPTi3 + 사족보행 로봇개 (Unitree B2, bases/dog_model.py).

오프라인에서는 '서서 버티는 동안의 몸통 흔들림'만 모델링한다.
걷기는 팔 하중까지 넣고 Isaac Lab 에서 학습한 정책이 담당한다 (scripts/train_dog.py → isaac/dog.py).
"""

from __future__ import annotations

import numpy as np

from . import dog_model
from .base import MobileBase
from ..seam import rot_axis


class Quadruped(MobileBase):
    name = "quadruped"
    control_dt = 1 / 60

    def __init__(self, floor_z: float = 0.0, body_height_m: float = dog_model.WORK_HEIGHT,
                 payload_kg: float = 40.0, sway_amp_m: float = 0.003, sway_hz: float = 1 / 60,
                 tilt_amp_deg: float = 0.26, imu_comp: float = 0.9, loc_sigma_m: float = 0.015, **kw):
        # 흔들림 값은 Isaac 물리에서 다리를 고정하고 용접한 실행에서 쟀다 (2026-12-12): 팔이 움직이는 30초 동안
        # 몸통이 3~4 mm·0.5° 천천히 쏠리고 (100초면 9~11 mm), 다리 엔코더로 알 수 없는 몫은 약 9 %. 실물 측정으로 바꿀 것.
        super().__init__(**kw)
        self.floor_z = floor_z
        self.body_height_m = body_height_m
        self.payload_kg = payload_kg
        self.sway_amp = sway_amp_m
        self.sway_hz = sway_hz
        self.tilt_amp = np.deg2rad(tilt_amp_deg)
        self.imu_comp = imu_comp            # 흔들림 중 다리 엔코더로 아는 비율 (0~1)
        self.loc_sigma_m = loc_sigma_m
        self._loc_err = np.zeros(3)
        self._phase = 0.0
        if np.allclose(self.mount_offset, np.eye(4)):
            self.mount_offset = dog_model.mount_offset()

    def up_vector(self, seam):
        return np.array([0.0, 0.0, 1.0])

    def approach_pose(self, seam, standoff_m: float = 0.45, side: float = 1.0):
        # 팔 바닥이 몸통 중심보다 앞에 있고, 토치가 머리(중심에서 0.43 m 앞)와 떨어지도록 3 cm 더 물러선다
        return super().approach_pose(seam, standoff_m + self.mount_offset[0, 3] + 0.03, side)

    def standing_point(self, seam, guess):
        g = guess.copy(); g[2] = self.floor_z + self.body_height_m
        return g

    def move_to(self, target, dt=0.05):
        path = super().move_to(target, dt)
        self._loc_err = np.array([*self.rng.normal(0, self.loc_sigma_m, 2), 0.0])
        self._phase = self.rng.uniform(0, 2 * np.pi)
        return path

    def _sway(self, t):
        w = 2 * np.pi * self.sway_hz
        dp = np.array([self.sway_amp * np.sin(w * t + self._phase),
                       0.6 * self.sway_amp * np.sin(1.7 * w * t),
                       0.5 * self.sway_amp * np.sin(2.3 * w * t + 1.0)])
        roll = self.tilt_amp * np.sin(w * t + 0.5)
        pitch = 0.7 * self.tilt_amp * np.sin(1.3 * w * t)
        R = rot_axis(np.array([1.0, 0, 0]), roll) @ rot_axis(np.array([0, 1.0, 0]), pitch)
        return dp, R

    def true_pose(self, t):
        dp, R = self._sway(t)
        T = self.pose.copy()
        T[:3, :3] = T[:3, :3] @ R
        T[:3, 3] += self._loc_err + T[:3, :3] @ dp
        return T

    def measured_pose(self, t):
        """관절 상태추정으로 흔들림의 imu_comp 만큼만 안다."""
        dp, R = self._sway(t)
        k = self.imu_comp
        # 각도는 축-각으로 비율 조정
        ang = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
        if ang > 1e-9:
            ax = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(ang))
            Rm = rot_axis(ax, k * ang)
        else:
            Rm = np.eye(3)
        T = self.pose.copy()
        T[:3, :3] = T[:3, :3] @ Rm
        T[:3, 3] += T[:3, :3] @ (k * dp)
        return T

    def feasibility(self, seam):
        issues = []
        load = 10.9 + self.tool_mass_kg
        if load > self.payload_kg:
            issues.append(f"로봇개 가반하중 초과: {load:.1f} > {self.payload_kg} kg")
        elif load > 0.7 * self.payload_kg:
            issues.append(f"하중 {load:.1f}kg 이 가반하중의 70% 를 넘음 — 보행 안정성 학습 필요")
        return issues
