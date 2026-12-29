"""4단계 준비: 용접선(seam) 경로와 위빙 패턴, 토치 자세 생성.

모든 좌표는 월드 좌표 [m] 기준. WPS 의 mm 단위는 여기서 m 로 바꾼다.
결과는 (N, 4, 4) 동차변환 배열: 각 시점의 토치 TCP 목표 자세.
TCP 의 +Z 축이 토치 노즐 방향(모재를 향함)이다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bead import pass_levels, pass_motion
from .wps import WPS


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    if n < 1e-12:
        raise ValueError("0 벡터는 정규화할 수 없음")
    return v / n


def rot_axis(axis: np.ndarray, ang: float) -> np.ndarray:
    """로드리게스 회전 행렬."""
    a = _unit(np.asarray(axis, float))
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(ang) * k + (1 - np.cos(ang)) * (k @ k)


@dataclass
class Seam:
    """폴리라인 용접선. points: (M,3) [m], surface_normal: 모재 면 법선(바깥쪽).

    normals: 점마다 법선이 크게 다른 이음(배관·기둥 원주)만 준다. surface_normal 을 따로 주지 않으면 그 평균이다.
    whole: 이 조각을 잘라낸 원래 이음. 레이저는 조각 끝 너머를 앞서 보므로, 휜 이음에서는 그다음 모양을 알아야 한다."""
    points: np.ndarray
    surface_normal: np.ndarray | None = None
    normals: np.ndarray | None = None
    whole: "Seam | None" = None

    def __post_init__(self):
        self.points = np.asarray(self.points, float)
        if self.normals is not None:
            self.normals = np.asarray(self.normals, float)
            self.surface_normal = self.normals.mean(axis=0) if self.surface_normal is None else self.surface_normal
        self.surface_normal = _unit(np.asarray(self.surface_normal, float))
        if self.points.ndim != 2 or self.points.shape[1] != 3 or len(self.points) < 2:
            raise ValueError("points 는 (M>=2, 3)")

    @property
    def length(self) -> float:
        return float(np.sum(np.linalg.norm(np.diff(self.points, axis=0), axis=1)))

    @property
    def ring(self) -> bool:
        """한 바퀴 돌아 제자리에서 만나는 이음인가."""
        return bool(np.linalg.norm(self.points[0] - self.points[-1]) < 1e-6)

    def transformed(self, T: np.ndarray) -> "Seam":
        return Seam(self.points @ T[:3, :3].T + T[:3, 3], T[:3, :3] @ self.surface_normal,
                    None if self.normals is None else self.normals @ T[:3, :3].T,
                    None if self.whole is None else self.whole.transformed(T))

    def normal(self, s) -> np.ndarray:
        """호장 s[m] 위치의 면 법선. s 가 배열이면 (N,3)."""
        if self.normals is None:
            return np.broadcast_to(self.surface_normal, (*np.shape(s), 3))
        cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(self.points, axis=0), axis=1))])
        n = np.stack([np.interp(s, cum, self.normals[:, k]) for k in range(3)], axis=-1)
        return n / np.linalg.norm(n, axis=-1, keepdims=True)

    def part(self, a: float, b: float) -> "Seam":
        """호장 a~b [m] 만 잘라낸 용접선. 법선이 도는 이음은 4 mm 마다 한 점 (pipe_seam 과 같은 간격)."""
        s = np.linspace(a, b, 10 if self.normals is None else max(10, int(np.ceil((b - a) / 0.004)) + 1))
        ns = None if self.normals is None else self.normal(s)
        return Seam(self.sample(s)[0], self.surface_normal if ns is None else None, ns, self.whole or self)

    def sample(self, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """호장 s[m] 위치의 점과 접선."""
        seg = np.diff(self.points, axis=0)
        seg_len = np.linalg.norm(seg, axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg_len)])
        s = np.clip(np.asarray(s, float), 0.0, cum[-1])
        idx = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(seg) - 1)
        t = (s - cum[idx]) / seg_len[idx]
        pts = self.points[idx] + seg[idx] * t[:, None]
        tans = seg[idx] / seg_len[idx][:, None]
        return pts, tans


def pipe_seam(center, axis, radius_m: float, a0: float, a1: float, n: int | None = None) -> Seam:
    """배관 원주 이음의 호. radius_m: 홈 바닥까지, 각도 [rad]: 12시 = 0, axis 를 앞에 두고 볼 때 시계 반대 방향이 +."""
    axis = _unit(np.asarray(axis, float))
    up = np.array([0, 0, 1.0]) - axis[2] * axis
    up = _unit(up) if np.linalg.norm(up) > 1e-6 else np.array([1.0, 0, 0])     # 세로 배관은 +X 를 12시로
    a = np.linspace(a0, a1, n or max(5, int(np.ceil(abs(a1 - a0) * radius_m / 0.004)) + 1))      # 4 mm 마다 한 점
    ns = np.cos(a)[:, None] * up + np.sin(a)[:, None] * np.cross(axis, up)
    return Seam(np.asarray(center, float) + radius_m * ns, normals=ns)


def column_seam(center, side_m: float, corner_m: float, depth_m: float) -> Seam:
    """각형강관 기둥의 수평 이음 한 바퀴. 한 면의 가운데에서 시작해 위에서 볼 때 시계 방향으로 돈다.

    side_m: 바깥 변, corner_m: 모서리 바깥 반지름, depth_m: 홈 깊이 (점은 홈 바닥에 놓인다).
    4등분하면 조각마다 모서리 하나와 양쪽 면의 절반씩이다. 아크를 켜고 끄는 자리가 평평한 면에 오고, 모서리는 레이저가 먼저 본 뒤에 도착한다."""
    h, r = side_m / 2 - corner_m, corner_m - depth_m
    if r <= 0 or h <= 0:
        raise ValueError("모서리 반지름은 홈 깊이보다 크고 변의 절반보다 작아야 함")
    flat, bend = np.linspace(0, h, max(2, int(np.ceil(h / 0.02)) + 1)), np.linspace(0, np.pi / 2, 17)
    pts, ns = [], []
    for a, y, x in [(0.0, -y, h) for y in flat] + [(a, -h, h) for a in bend[1:]] + [(np.pi / 2, -h, x) for x in flat[-2::-1]]:
        ns.append([np.cos(a), -np.sin(a), 0.0])
        pts.append(np.array([x, y, 0.0]) + r * np.array(ns[-1]))
    turns = [rot_axis(np.array([0, 0, 1.0]), -k * np.pi / 2).T for k in range(4)]
    pts, ns = (np.vstack([np.array(v)[k > 0:] @ R for k, R in enumerate(turns)]) for v in (pts, ns))      # 이어지는 점은 한 번만
    return Seam(np.asarray(center, float) + pts, surface_normal=[0, 0, 1], normals=ns)      # 기둥의 현장 오차는 바닥면에서의 이동·회전과 높이다


def position_of(normal, tangent) -> str:
    """그 자리의 용접 자세 (맞대기 판재 기준): 1G 아래보기, 2G 수평, 3G 수직, 4G 위보기."""
    up = float(_unit(np.asarray(normal, float))[2])
    if up > 0.7071:
        return "1G"
    if up < -0.7071:
        return "4G"
    return "3G" if abs(_unit(np.asarray(tangent, float))[2]) > 0.7071 else "2G"


def site_shift(seam: Seam, lateral_m: float = 0.0, normal_m: float = 0.0, yaw_rad: float = 0.0) -> np.ndarray:
    """현장 오차 (4x4): 실제 용접선 = 이 변환 @ BIM 용접선. 시작점을 옆·법선으로 옮기고 면 안에서 돌린다."""
    p, tan = seam.points[0], _unit(seam.points[1] - seam.points[0])
    T = np.eye(4)
    T[:3, :3] = rot_axis(seam.surface_normal, yaw_rad)
    T[:3, 3] = p - T[:3, :3] @ p + lateral_m * np.cross(seam.surface_normal, tan) + normal_m * seam.surface_normal
    return T


def weave_offset(t: np.ndarray, wps: WPS) -> tuple[np.ndarray, np.ndarray]:
    """시간 t[s] 에서의 (횡방향, 진행방향) 위빙 변위 [m]."""
    w = wps.weaving
    A = w.amplitude_mm / 1000.0
    if w.pattern == "none" or A == 0:
        z = np.zeros_like(t)
        return z, z
    f = w.frequency_hz
    phase = (t * f) % 1.0
    if w.pattern == "triangle":
        lat = A * (4 * np.abs(phase - 0.5) - 1)          # -A..A 삼각파
        return lat, np.zeros_like(t)
    if w.pattern == "circle":
        ang = 2 * np.pi * phase
        return A * np.sin(ang), A * 0.5 * np.cos(ang)
    # zigzag: 양 끝에서 dwell
    period = 1.0 / f
    dwell_frac = min(0.4, w.dwell_s / period) if period > 0 else 0.0
    move = 0.5 - dwell_frac
    lat = np.empty_like(t)
    for i, p in enumerate(phase):
        if p < move:
            lat[i] = -A + 2 * A * (p / move)
        elif p < 0.5:
            lat[i] = A
        elif p < 0.5 + move:
            lat[i] = A - 2 * A * ((p - 0.5) / move)
        else:
            lat[i] = -A
    return lat, np.zeros_like(t)


def travel(length_m: float, wps: WPS, dt: float, pass_index: int | None = None, start_mm: float = 0.0):
    """(시각 [s], 그때의 용접선 위치 [m], 위빙 진폭의 배율). 틈을 쟀으면 자리마다 속도가 다르다. start_mm: 시작점이 wps.gap_mm 의 어느 위치인가."""
    grid = np.linspace(0.0, length_m, max(2, int(np.ceil(length_m / 0.001)) + 1))
    speed, amp = (wps.travel_speed_mm_s, wps.weaving.amplitude_mm) if pass_index is None else pass_motion(wps, pass_index, grid * 1000 + start_mm)
    slow = np.broadcast_to(1000.0 / speed, len(grid))                                       # 1 m 가는 데 걸리는 시간
    at = np.r_[0.0, np.cumsum((slow[1:] + slow[:-1]) / 2 * np.diff(grid))]
    times = np.arange(0.0, at[-1] + 1e-9, dt)
    s = np.interp(times, at, grid)
    return times, s, np.interp(s, grid, np.broadcast_to(amp, len(grid))) / (wps.weaving.amplitude_mm or 1.0)


def torch_trajectory(seam: Seam, wps: WPS, dt: float = 0.01, start_offset_mm: float = 0.0,
                     pass_index: int | None = None, start_mm: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """용접선을 따라가는 토치 TCP 목표 자세.

    반환: (times[N], poses[N,4,4])
    start_offset_mm: 법선 방향으로 띄우는 높이.
    pass_index: 다층 용접의 패스 번호. 주면 앞 패스가 채운 높이에서 시작하고, 틈을 쟀으면 자리마다 속도와 위빙 폭을 맞춘다.
    start_mm: seam 의 시작이 wps.gap_mm 의 어느 위치인가.
    """
    times, s, wide = travel(seam.length, wps, dt, pass_index, start_mm)
    lat, lon = weave_offset(times, wps)
    lat = lat * wide
    if pass_index is not None:
        start_offset_mm = np.broadcast_to(start_offset_mm + pass_levels(wps, pass_index, s * 1000 + start_mm)[0], len(s))[:, None]
    s_w = np.clip(s + lon, 0, seam.length)
    pts, tans = seam.sample(s_w)
    ns = seam.normal(s_w)
    lateral = np.cross(ns, tans)
    lateral /= np.linalg.norm(lateral, axis=1, keepdims=True)
    pts = pts + lateral * lat[:, None] + ns * (start_offset_mm / 1000.0)

    work = np.deg2rad(90.0 - wps.work_angle_deg)   # 법선에서 기운 양
    trav = np.deg2rad(wps.travel_angle_deg)
    poses = np.zeros((len(times), 4, 4))
    for i in range(len(times)):
        z = -ns[i]                                   # 기본: 면을 수직으로 내려봄
        z = rot_axis(tans[i], work) @ z              # 작업각: 진행축 기준 회전
        z = rot_axis(lateral[i], -trav) @ z          # 진행각(push 양수)
        z = _unit(z)
        x = _unit(tans[i] - np.dot(tans[i], z) * z)
        y = np.cross(z, x)
        poses[i, :3, :3] = np.column_stack([x, y, z])
        # TCP 는 노즐 끝: 모재 점에서 -z 방향으로 CTWD 만큼 떨어짐
        poses[i, :3, 3] = pts[i] - z * (wps.ctwd_mm / 1000.0)
        poses[i, 3, 3] = 1.0
    return times, poses


def seam_points_from_poses(poses: np.ndarray, wps: WPS) -> np.ndarray:
    """토치 자세 → 아크가 닿는 모재 위 점 (TCP + z·CTWD)."""
    return poses[:, :3, 3] + poses[:, :3, 2] * (wps.ctwd_mm / 1000.0)
