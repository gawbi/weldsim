"""비드 근사 모델과 결함 주입.

Isaac Sim 은 아크·용융풀을 물리로 풀지 않으므로, 비드는 경험식으로 크기를 정하고
경로를 따라 세그먼트(메시/캡슐)를 남기는 방식으로 표현한다.
정량적인 용접 품질 예측이 필요하면 이 모듈을 FEM 툴 결과나 실측 데이터로 교체한다.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .groove import groove_of
from .wps import WPS

DEFECT_TYPES = ("porosity", "undercut", "lack_of_fusion", "crack", "excess_reinforcement")


@dataclass
class BeadSegment:
    center: np.ndarray        # 모재 위 중심점 [m]
    direction: np.ndarray     # 진행 방향 단위벡터
    width_m: float
    height_m: float
    pass_index: int


@dataclass
class Defect:
    kind: str
    position: np.ndarray
    size_mm: float


@dataclass
class Bead:
    segments: list[BeadSegment] = field(default_factory=list)
    defects: list[Defect] = field(default_factory=list)


def bead_cross_section(wps: WPS) -> tuple[float, float]:
    """비드 폭, 높이 [mm] 근사.

    단면을 포물선(A = 2/3·w·h)으로 보고, 폭/높이 비율은 전압과 위빙에 따라 커진다고 둔다.
    (정성적 경향만 맞춘 근사식 — 실제 값으로 교정 필요)
    """
    A = wps.deposition_area_mm2()
    ratio = 2.0 + 0.08 * (wps.voltage_v - 20.0)          # 전압↑ → 넓고 낮게
    ratio = max(1.2, ratio)
    w = np.sqrt(1.5 * A * ratio)
    h = 1.5 * A / w
    w += 2.0 * wps.weaving.amplitude_mm                   # 위빙 진폭만큼 퍼짐
    h = 1.5 * A / w
    return float(w), float(h)


CAP_MM = 0.5                      # 다 채운 뒤 판 윗면 위로 더 쌓는 높이
LAST_MM = 1.3                     # 마지막 패스를 시작할 때 남겨 두는 홈 깊이: 레이저가 홈 벽을 볼 수 있어야 한다 (find_groove 는 판두께의 8 % 보다 얕은 홈을 버린다)


def pass_groove(wps: WPS, pass_index: int, s_mm=None):
    """이 패스를 쌓을 때의 홈: 높이를 다시 잰 뒤의 패스는 그때까지 좁아진 틈으로 본다."""
    g = groove_of(wps, s_mm)
    if g is None or not wps.filled_mm or pass_index < wps.filled_mm[0]:
        return g
    return replace(g, gap_mm=np.maximum(g.gap_mm - wps.closed_mm, 0.0))


def pass_area(wps: WPS, pass_index: int, s_mm=None):
    """이 패스를 쌓기 전·후까지 쌓인 단면적 [mm²].

    틈을 쟀으면(wps.gap_mm) 홈을 다 채우도록 자리마다 나눈다: 마지막 패스는 LAST_MM 남은 데서 시작하고 그 아래는 똑같이 나눈다.
    중간에 높이를 다시 쟀으면(wps.filled_mm) 그 패스부터는 잰 높이에서 시작해 남은 만큼을 똑같이 나눈다."""
    if wps.gap_mm is None:
        A = wps.deposition_area_mm2()
        return pass_index * A, (pass_index + 1) * A
    g, n = pass_groove(wps, pass_index, s_mm), wps.passes
    total = g.area_mm2 + CAP_MM * g.width(g.depth_mm)
    if wps.filled_mm and pass_index >= wps.filled_mm[0]:
        k0, s, level = wps.filled_mm[:3]
        have = g.area_to(np.mean(level) if s_mm is None else np.interp(s_mm, s, level))
        def upto(k):
            even = (total - have) * (k - k0) / (n - k0)
            if k in (k0, n) or not wps.closed_mm:                       # closed_mm 을 남기지 않던 때의 기록은 똑같이 나눈 것이다
                return have + even
            least = 1.02 * wps.heat_input_kj_mm.lo / wps.heat_input() * wps.deposition_area_mm2()       # 입열량 하한에서 쌓이는 양
            return have + np.minimum(even, np.maximum(g.area_to(g.depth_mm - LAST_MM) - have, least))      # 여기서도 마지막 층 앞에는 레이저가 볼 홈을 남긴다
        return upto(pass_index), upto(pass_index + 1)
    n = (wps.filled_mm[3:] or [wps.filled_mm[0] + 1])[0] if wps.filled_mm else n                    # 다시 재기 전의 패스들은 처음 계획 그대로 (넷째 값 = 처음 계획한 패스 수)
    below = np.minimum(total * (n - 1) / n, g.area_to(g.depth_mm - LAST_MM))
    at = lambda k: total if k == n else below * k / max(n - 1, 1)      # noqa: E731
    return at(pass_index), at(pass_index + 1)


def pass_motion(wps: WPS, pass_index: int, s_mm=None):
    """(진행 속도 [mm/s], 위빙 진폭 [mm]). 송급은 그대로 두고 속도로 채우는 양을 맞춘다. 홈이 비드보다 넓으면 그만큼 위빙을 넓힌다."""
    w = wps.weaving.amplitude_mm
    if wps.gap_mm is None:
        return wps.travel_speed_mm_s, w
    a, b = pass_area(wps, pass_index, s_mm)
    g = pass_groove(wps, pass_index, s_mm)
    plain = bead_cross_section(wps)[0] - 2 * w                        # 위빙 없는 비드 폭
    wide = g.width(np.minimum(g.fill_level(b), g.depth_mm))
    return (wps.deposition_area_mm2() * wps.travel_speed_mm_s / (b - a),
            np.clip((wide - plain) / 2, w, max(w, wps.weaving.amplitude_max_mm)))


def pass_levels(wps: WPS, pass_index: int, s_mm=None) -> tuple[float, float]:
    """이 패스를 쌓기 전·후의 표면 높이 [mm] (용접선 기준, 법선 방향). s_mm: 용접선 위치 (틈이 자리마다 다를 때)."""
    groove = pass_groove(wps, pass_index, s_mm)
    if groove is None:
        _, h = bead_cross_section(wps)
        return pass_index * h * 0.8, (pass_index * 0.8 + 1) * h
    return tuple(groove.fill_level(a) for a in pass_area(wps, pass_index, s_mm))


def laid_levels(wps: WPS, pass_index: int, s_mm=None, melt_yield: float = 1.0) -> tuple[float, float]:
    """실제로 쌓인 표면 높이 [mm] (이 패스를 쌓기 전·후). 패스마다 계획한 양의 melt_yield 배만 쌓인다 (그리기용, 로봇은 모른다)."""
    laid = [0.0]
    for k in range(pass_index + 1):
        a, b = pass_area(wps, k, s_mm)
        laid.append(laid[-1] + melt_yield * (b - a))
    g = groove_of(wps, s_mm)
    return g.fill_level(laid[-2]), g.fill_level(laid[-1])


def weave_centerline(arc_points: np.ndarray, wps: WPS, dt: float) -> np.ndarray:
    """위빙 한 주기 이동평균 → 비드 중심선. 용융풀은 토치의 좌우 왕복이 아니라 그 평균을 따라간다."""
    f = wps.weaving.frequency_hz if wps.weaving.pattern != "none" else 0.0
    half = int(round(0.5 / (f * dt))) if f > 0 else 0
    n = len(arc_points)
    cum = np.vstack([np.zeros(3), np.cumsum(arc_points, axis=0)])
    i = np.arange(n)
    k = np.minimum(np.minimum(i, n - 1 - i), half)      # 양 끝에서는 창을 좁혀 길이를 지킨다
    return (cum[i + k + 1] - cum[i - k]) / (2 * k + 1)[:, None]


def build_bead(arc_points: np.ndarray, wps: WPS, pass_index: int = 0, dt: float = 0.05, start_mm: float = 0.0) -> Bead:
    """start_mm: 첫 아크 점의 용접선 위치 (구간의 일부만 다시 용접할 때)."""
    stride = max(1, round(0.25 / dt))                     # 0.25 초마다 한 토막
    arc_points = weave_centerline(arc_points, wps, dt)
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(arc_points, axis=0), axis=1))] * 1000 + start_mm
    w, h = bead_cross_section(wps)
    groove = pass_groove(wps, pass_index, s)
    if groove is not None:
        l0, l1 = pass_levels(wps, pass_index, s)
        w, h = groove.width(np.minimum(l1, groove.depth_mm)), l1 - l0
    w, h = np.broadcast_to(w, len(s)), np.broadcast_to(h, len(s))
    segs = []
    for i in range(0, len(arc_points) - stride, stride):
        a, b = arc_points[i], arc_points[i + stride]
        d = b - a
        n = np.linalg.norm(d)
        if n < 1e-9:
            continue
        segs.append(BeadSegment((a + b) / 2, d / n, float(w[i]) / 1000.0, float(h[i]) / 1000.0, pass_index))
    return Bead(segs)


def inject_defects(bead: Bead, wps: WPS, path_error_mm: np.ndarray, rng: np.random.Generator,
                   base_rate_per_m: float = 0.5) -> Bead:
    """결함 주입 규칙(시뮬레이션용 가정):

    - 경로 오차가 허용치를 넘는 구간 → lack_of_fusion / undercut 확률 증가
    - 입열량이 범위 밖 → 낮으면 lack_of_fusion, 높으면 undercut
    - 나머지는 길이당 기본 확률로 porosity
    Replicator 합성 데이터용으로도 쓰기 위해 결함 위치·크기를 남긴다.
    """
    if not bead.segments:
        return bead
    hi = wps.heat_input()
    n_seg = len(bead.segments)
    err_per_seg = np.interp(np.linspace(0, 1, n_seg), np.linspace(0, 1, len(path_error_mm)), path_error_mm)
    seg_len = np.mean([0.0] + [np.linalg.norm(bead.segments[i + 1].center - bead.segments[i].center)
                               for i in range(n_seg - 1)])
    for i, seg in enumerate(bead.segments):
        p_por = base_rate_per_m * seg_len
        if rng.random() < p_por:
            bead.defects.append(Defect("porosity", seg.center.copy(), float(rng.uniform(0.5, 2.0))))
        over = err_per_seg[i] / max(wps.path_tol_mm, 1e-6)
        if over > 1.0 and rng.random() < min(0.9, 0.3 * over):
            kind = "lack_of_fusion" if rng.random() < 0.6 else "undercut"
            bead.defects.append(Defect(kind, seg.center.copy(), float(rng.uniform(1.0, 4.0))))
    if hi < wps.heat_input_kj_mm.lo:
        bead.defects.append(Defect("lack_of_fusion", bead.segments[n_seg // 2].center.copy(), 5.0))
    elif hi > wps.heat_input_kj_mm.hi:
        bead.defects.append(Defect("undercut", bead.segments[n_seg // 2].center.copy(), 3.0))
    return bead
