"""비드 외관 검사 AI: 정상 비드의 단면만 외워 두고, 그와 다르게 생긴 자리를 가려낸다 (불량 표본 없이 배운다).

방법은 ~/화낙로봇/bead.py 와 같다 (PatchCore, Roth 외 CVPR 2022 의 기억 은행 + 최근접 거리, 특징 = 높이 단면 그대로).
  scan    용접이 끝난 비드를 토치의 줄 레이저로 훑은 높이 지도 [mm] (행: 용접선 ROW_MM 간격, 열: 옆 CELL_MM 간격)
  Bank    정상 단면의 은행. score = 가장 가까운 정상 단면과 가장 많이 다른 칸의 차이 [mm]

표면 모양은 화면에 그리는 비드(isaac/weld_fx.py)와 같은 식이다. 다만 덧살(틈을 재고 용접한 것)의 가장자리는 턱 없이 판에 닿는 것으로 본다. 결함 모양은 가정이다:
  기공 = 지름 size 의 반구 구멍(마지막 패스의 것은 모두 표면에 열린 것으로 본다), 언더컷 = 비드 가장자리의 깊이 size 골.
  융합 불량과 아래 패스의 기공은 표면에 흔적이 없다 → 이 검사로는 못 찾는다 (실제로도 초음파·방사선의 몫).
"""

from __future__ import annotations

import numpy as np

from .bead import pass_groove, pass_levels
from .sensor import LaserLine, seam_frame

ROW_MM, CELL_MM, HALF_MM = 0.5, 0.5, 12.0    # 틈 8 mm 면 비드 반폭이 약 11 mm
Y = np.arange(-HALF_MM, HALF_MM + 1e-9, CELL_MM)
CROWN_MM, RIPPLE_MM = 0.5, 0.085              # weld_fx.BeadMesh 와 같은 값
VISIBLE = ("porosity", "undercut")
MARGIN = 1.2                                  # 한계 = 떼어 둔 정상 비드의 가장 큰 점수 × 이 값


def on_surface(d, seam, wps) -> bool:
    """마지막 패스의, 표면에 흔적이 남는 결함인가. 결함 위치는 그 패스를 쌓기 전 높이에 있다."""
    _, q, t, lat = seam_frame(seam, d.position)
    h = np.dot(d.position - q, np.cross(t, lat)) * 1000
    return d.kind in VISIBLE and bool(h > pass_levels(wps, wps.passes - 1)[0] / 2)


def dent(kind: str, size_mm: float, ds, dy) -> np.ndarray:
    """결함이 비드 표면을 파낸 깊이 [mm]. ds: 결함 중심에서 용접선 방향 거리, dy: 옆 거리 (언더컷은 비드 가장자리에서 잰다)."""
    if kind == "porosity":
        return np.sqrt(np.maximum((size_mm / 2) ** 2 - ds ** 2 - dy ** 2, 0))
    return size_mm * np.exp(-(ds / 4.0) ** 2 - (dy / 0.6) ** 2)


def scan(bead, seam, wps, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """(행마다의 용접선 위치 [mm], 높이 지도 [mm]). 틈을 쟀으면(wps.gap_mm) 줄마다 그 자리의 홈과 견준다: 틈의 위치는 seam 의 시작에서 잰 것이어야 한다."""
    last = wps.passes - 1
    f = [seam_frame(seam, x.center) for x in bead.segments if x.pass_index == last]
    at = np.array([x[0] for x in f]) * 1000
    side = np.array([np.dot(x.center - b[1], b[3]) for x, b in zip([x for x in bead.segments if x.pass_index == last], f)]) * 1000
    k = np.argsort(at)
    s = np.arange(at.min(), at.max(), ROW_MM)
    yc = np.interp(s, at[k], side[k])[:, None]
    g, level = pass_groove(wps, last, s[:, None]), pass_levels(wps, last, s[:, None])[1]
    half = np.broadcast_to(g.width(np.minimum(level, g.depth_mm)) / 2, yc.shape)
    u = np.clip((Y - yc) / half, -1, 1)
    ph = 2 * np.pi * (s[:, None] / (wps.travel_speed_mm_s / max(wps.weaving.frequency_hz, 1e-6)) + 0.55 * u ** 2)
    rough = np.zeros((len(s), len(Y)))
    for i in range(1, len(s)):                                      # 이웃한 줄끼리 이어지는 잔 요철
        rough[i] = 0.93 * rough[i - 1] + rng.normal(0, 0.006, len(Y))
    edge = np.minimum(level, g.depth_mm)                              # 덧살이 있어도 가장자리는 판 높이에서 닿는다
    metal = edge + (level - edge + CROWN_MM) * (1 - u ** 2) + (RIPPLE_MM * (np.sin(ph) - 0.4 * np.sin(2 * ph)) + rough) * (1 - u ** 4)
    z = np.maximum(metal, g.height(Y))                                # 토치가 조금 밀려도 쇳물은 양쪽 홈 벽까지 젖는다
    for d in bead.defects:
        if not on_surface(d, seam, wps):
            continue
        a, b = seam_frame(seam, d.position)[0] * 1000, float(rng.uniform(-0.6, 0.6))
        c, w = np.interp(a, s, yc[:, 0]), np.interp(a, s, half[:, 0])
        z -= dent(d.kind, d.size_mm, s[:, None] - a, Y - c - (b if d.kind == "porosity" else np.sign(b)) * w)
    ls = LaserLine()
    per_cell = CELL_MM / (2 * ls.height_m * 1000 * np.tan(np.radians(ls.fov_deg)) / ls.rays)                   # 한 칸에 드는 레이저 점의 수
    z = z + rng.normal(0, ls.noise_mm / np.sqrt(per_cell), z.shape)
    # 튄 점과 빠진 점: 칸 안의 중앙값이 대부분 걸러 낸다. 칸의 점 절반 이상이 나쁘면 버리고 앞뒤 줄의 같은 칸으로 메운다 (옆 칸으로 메우면 홈 벽이 꺾이는 자리에서 0.4 mm 어긋난다)
    bad = rng.binomial(round(per_cell), ls.dropout + ls.outlier, z.shape) > per_cell / 2
    side = (np.roll(z, 1, axis=1) + np.roll(z, -1, axis=1)) / 2
    near = np.where(bad, np.nan, z)
    near = np.array([near[:-2], near[1:-1], near[2:]])
    lost = np.isnan(near).all(axis=0)                                                                              # 세 줄이 다 나쁜 칸만 옆 칸의 평균
    near[:, lost] = side[1:-1][lost]
    return s, np.nanmedian(near, axis=0)[np.r_[0, :len(s) - 2, len(s) - 3]]                                          # 이웃 세 줄의 중앙값


class Bank:
    def __init__(self, normal: list[np.ndarray], held: list[np.ndarray], size: int = 3000, seed: int = 0):
        """normal: 외울 정상 높이 지도들. held: 외우지 않고 떼어 두어 한계를 정하는 정상 높이 지도들."""
        rows = np.vstack(normal)
        self.rows = rows[np.random.default_rng(seed).permutation(len(rows))[:size]]
        self.limit = 0.0
        self.limit = MARGIN * max(self.score(z).max() for z in held)

    def score(self, strip: np.ndarray) -> np.ndarray:
        """행마다의 점수 [mm]."""
        d2 = (strip ** 2).sum(1)[:, None] + (self.rows ** 2).sum(1) - 2 * strip @ self.rows.T
        return np.abs(strip - self.rows[d2.argmin(1)]).max(1)

    def spots(self, s: np.ndarray, strip: np.ndarray, join_mm: float = 3.0) -> list[tuple[float, float, float]]:
        """정상과 다른 구간들: (시작 mm, 끝 mm, 가장 큰 점수)."""
        x = self.score(strip)
        out = []
        for i in np.flatnonzero(x > self.limit):
            if out and s[i] - out[-1][1] <= join_mm:
                out[-1] = (out[-1][0], s[i], max(out[-1][2], x[i]))
            else:
                out.append((s[i], s[i], x[i]))
        return [tuple(round(float(v), 2) for v in r) for r in out]
