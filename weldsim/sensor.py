"""레이저 용접선 센서: 토치 앞에서 홈 단면을 재고, 홈 바닥선 위치로 토치 목표를 보정한다.

  LaserLine.read  부채꼴 레이저로 잰 거리 → 센서 좌표의 단면 점 (잡음·결측·튀는 값 포함)
  find_groove     단면 점 → 홈 윗면 중심. 판재 면과 양쪽 경사면을 직선으로 맞춰 두 모서리의 중점을 쓴다
  SeamTracker     BIM 용접선과 실제 홈의 차이를 추정해 토치 목표를 옮긴다

거리를 재는 대상(world)만 바꿔 끼운다: 오프라인 = GrooveWorld(해석식), Isaac = PhysxWorld(레이캐스트).
센서 사양은 시중 용접선 추적 센서를 흉내 낸 가정값이다. 실물이 정해지면 LaserLine 의 값만 바꾼다.

한계: 홈 단면으로는 용접선 **방향** 오차(시작점이 앞뒤로 밀림)를 알 수 없다. 끝단 검출이 따로 필요하다.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .groove import VGroove, groove_of
from .seam import Seam, rot_axis


class SeamNotFound(RuntimeError):
    """홈을 못 찾거나 놓침 → 추측으로 용접하지 않고 멈춘다."""


# --------------------------------------------------------------------------- 좌표
def seam_frame(seam: Seam, p: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """점 p 에 가장 가까운 용접선 위치. 반환: (호장 s, 그 점, 접선, 옆방향). 양 끝은 직선으로 연장 (한 바퀴 도는 이음은 끝이 없으니 그대로)."""
    a = seam.points[:-1]
    d = np.diff(seam.points, axis=0)
    L = np.linalg.norm(d, axis=1)
    u = np.einsum("ij,ij->i", p - a, d) / L ** 2
    lo = np.zeros(len(u)); hi = np.ones(len(u))
    if not seam.ring:
        lo[0], hi[-1] = -np.inf, np.inf
    u = np.clip(u, lo, hi)
    q = a + u[:, None] * d
    k = int(np.argmin(np.linalg.norm(p - q, axis=1)))
    t = d[k] / L[k]
    s = float(L[:k].sum() + u[k] * L[k])
    lat = np.cross(seam.normal(s), t)
    return s, q[k], t, lat / np.linalg.norm(lat)


def _rotation(v: np.ndarray) -> np.ndarray:
    """회전벡터 → 회전행렬."""
    a = float(np.linalg.norm(v))
    return rot_axis(v, a) if a > 1e-12 else np.eye(3)


def _nearest(seam: Seam, P: np.ndarray):
    """seam_frame 을 점 여러 개에 한꺼번에 (휜 이음용). 반환: (이음 위의 점, 옆방향, 법선)."""
    a, d = seam.points[:-1], np.diff(seam.points, axis=0)
    L = np.linalg.norm(d, axis=1)
    c = P.mean(axis=0)
    far = np.linalg.norm(a - c, axis=1)
    j = np.flatnonzero(far <= far.min() + 2 * np.linalg.norm(P - c, axis=1).max() + 2 * L.max())       # 답이 될 수 있는 선분만
    v = P[:, None] - a[j]
    u = np.clip(np.einsum("nij,ij->ni", v, d[j]) / L[j] ** 2, 0, 1)
    v -= u[..., None] * d[j]
    i, m = np.arange(len(P)), np.argmin(np.einsum("nij,nij->ni", v, v), axis=1)
    k = j[m]
    n = seam.normal(np.concatenate([[0.0], np.cumsum(L)])[k] + u[i, m] * L[k])
    lat = np.cross(n, d[k])
    return P - v[i, m], lat / np.linalg.norm(lat, axis=1, keepdims=True), n


def _frame(seam: Seam, s: float) -> np.ndarray:
    """호장 s 자리의 좌표계 (진행, 옆, 법선). 방향은 꺾은선의 변이 아니라 법선에서 구해 매끄럽다."""
    (p,), (t,) = seam.sample(np.array([s]))
    T, n = np.eye(4), seam.normal(s)
    lat = np.cross(n, t)
    lat /= np.linalg.norm(lat)
    T[:3] = np.column_stack([np.cross(lat, n), lat, n, p])
    return T


class GrooveWorld:
    """해석식 홈: 두 윗면, 두 경사면, 이미 채운 높이 (틈이 있으면 빈 홈의 바닥은 받침)."""

    sees_bead = True                   # 레이저에 앞 패스의 비드가 보이는가

    def __init__(self, seam: Seam, groove: VGroove, gap_at=None):
        """gap_at: 실제 루트 간격. 용접선 위치 [m] → [mm]. 없으면 groove 의 값 그대로.

        level_mm: 채운 높이. laid 를 주면 (점 → 로봇이 쌓았다고 여기는 단면적) 그 양에 실제 용착 효율 melt_yield 를 곱해 높이를 정한다."""
        self.seam, self.groove, self.level_mm, self.gap_at, self.laid, self.melt_yield = seam, groove, 0.0, gap_at, None, 1.0
        self.closing = 0.0                                                # 쌓은 단면적 1 mm² 마다 틈이 좁아지는 양 [mm] (가로 수축)

    def _here(self, p: np.ndarray) -> tuple[VGroove, float]:
        """점 p 자리의 실제 홈과 채운 높이. 레이저 한 줄은 거의 한 단면에 놓인다."""
        g = self.groove if self.gap_at is None else replace(self.groove, gap_mm=float(self.gap_at(seam_frame(self.seam, p)[0])))
        if self.closing and self.laid is not None:
            g = replace(g, gap_mm=max(g.gap_mm - self.closing * float(self.laid(p)), 0.0))
        return g, self.level_mm if self.laid is None else float(g.fill_level(self.melt_yield * self.laid(p)))

    def _section(self, origin: np.ndarray, dirs: np.ndarray):
        """레이저가 닿는 곳의 단면에서 본 시작점 (옆, 높이) [mm] 과 광선의 (옆, 높이) 방향, 그 자리의 실제 홈과 채운 높이."""
        look, hit = dirs[len(dirs) // 2], origin
        for _ in range(3):
            _, q, tan, lat = seam_frame(self.seam, hit)
            n = np.cross(tan, lat)
            hit = origin + look * (np.dot(q - origin, n) / np.dot(look, n))
        y0, h0 = np.dot(origin - q, lat) * 1000, np.dot(origin - q, n) * 1000
        return y0, h0, dirs @ lat, dirs @ n, *self._here(hit)

    def cast(self, origin: np.ndarray, dirs: np.ndarray) -> np.ndarray:
        """레이저 광선들의 거리 [m], 못 맞으면 nan."""
        if self.seam.normals is not None:
            return self._cast_curved(origin, dirs)
        y0, h0, dy, dh, g, level = self._section(origin, dirs)
        with np.errstate(divide="ignore", invalid="ignore"):
            r_top = (g.depth_mm - h0) / dh
            r_fill = (level - h0) / dh
            k, e = 1 / g._tan, g.gap_mm / 2                         # 경사면: h = k·(|y| - 틈/2)
            r_l, r_r = (k * (y0 - e) - h0) / (dh - k * dy), (-k * (y0 + e) - h0) / (dh + k * dy)
        half = g.width(g.depth_mm) / 2
        best = np.full(len(dirs), np.nan)
        for r, ok in (
            (r_top, lambda y, h: np.abs(y) >= half),
            (r_fill, lambda y, h: np.abs(y) <= g.width(level) / 2),
            (r_l, lambda y, h: (y >= 0) & (h >= level) & (h <= g.depth_mm)),
            (r_r, lambda y, h: (y <= 0) & (h >= level) & (h <= g.depth_mm)),
        ):
            hit = np.isfinite(r) & (r > 0) & ok(y0 + r * dy, h0 + r * dh)
            best = np.where(hit & ~(best <= r), r, best)
        return best / 1000

    def _cast_curved(self, origin: np.ndarray, dirs: np.ndarray) -> np.ndarray:
        """면이 도는 이음. 모서리를 비스듬히 보면 윗면과 바닥이 서로 다른 단면에 있어서, 광선을 따라가며 둥근 면과 만나는 곳을 찾는다.

        광선 41개로 (옆, 높이) 를 구하고 사이는 잇는다. 바닥을 스쳐 지나가는 광선은 못 맞은 것(nan)으로 둔다."""
        g, level = self._here(origin + dirs[len(dirs) // 2] * 0.1)
        few = np.linspace(0, len(dirs) - 1, 41).astype(int)
        d = dirs[few]
        def at(r):
            P = (origin + r[..., None] * d).reshape(-1, 3)
            q, lat, n = _nearest(self.seam, P)
            return (np.einsum("ij,ij->i", a, b).reshape(r.shape) for a, b in ((P - q, lat), (P - q, n), (np.broadcast_to(d, (*r.shape, 3)).reshape(-1, 3), n)))
        top, r = max(g.depth_mm, level) / 1000 + 2e-4, np.zeros(len(d))
        for _ in range(6):                                                      # 가장 높은 면 바로 위까지 다가간다
            _, h, slope = at(r)
            r = r + (top - h) / np.minimum(slope, -0.1)
        y, h, _ = at(r + np.linspace(0, 0.04, 25)[:, None])                     # 거기서부터 40 mm
        hit = np.abs(h[0] - top) < 1e-4
        i = np.arange(len(dirs))                                                # 광선 사이, 걸음 사이를 잇는다
        k = np.minimum(np.searchsorted(few, i, "right") - 1, 39)
        t = (i - few[k]) / (few[k + 1] - few[k])
        r, y, h = (v[..., k] * (1 - t) + v[..., k + 1] * t for v in (r, y * 1000, h * 1000))
        w = np.arange(8)[:, None] / 8
        y, h = (np.concatenate([a * (1 - w) + b * w for a, b in zip(v[:-1], v[1:])]) for v in (y, h))
        gap = h - np.maximum(g.height(y), np.where(np.abs(y) <= g.width(level) / 2, level, 0.0))
        j = np.argmax(gap <= 0, axis=0)
        f = j - gap[j, i] / np.where(j > 0, gap[j, i] - gap[j - 1, i], 1.0)
        return np.where((j > 0) & hit[k] & hit[k + 1], r + 0.04 / 192 * f, np.nan)


def make_tracker(real_seam: Seam, wps, rng: np.random.Generator, lean_deg: float = 0.0, gap_at=None, bevel_err_deg: float = 0.0) -> "SeamTracker | None":
    """오프라인용 추적기. 홈이 없는 이음(필릿 등)은 아직 지원하지 않는다 → None. gap_at: 실제 루트 간격, bevel_err_deg: 실제 개선각 − 도면 (GrooveWorld, 로봇은 모른다)."""
    g = groove_of(wps)
    return None if g is None else SeamTracker(g, GrooveWorld(real_seam, replace(g, angle_deg=g.angle_deg + bevel_err_deg), gap_at), LaserLine(lean_deg=lean_deg, rng=rng))


# --------------------------------------------------------------------------- 센서
@dataclass
class LaserLine:
    lookahead_m: float = 0.035        # 아크 점보다 앞쪽
    height_m: float = 0.100           # 아크 점보다 위쪽 (토치 축 방향)
    lean_deg: float = 0.0             # 레이저를 아크 쪽으로 눕힌 각. 각형강관 모서리처럼 앞이 급히 꺾이면 똑바로 선 레이저는 홈을 스쳐 지나간다
    bracket_deg: float = 85.0         # 토치 축 둘레 장착각: 팔이 자연스럽게 뻗은 자세에서 진행 방향 앞을 본다
    fov_deg: float = 20.0             # 부채꼴 반각
    rays: int = 400
    noise_mm: float = 0.05            # 거리 잡음 1σ
    dropout: float = 0.05             # 반사가 안 돌아온 비율
    outlier: float = 0.02             # 스패터·아크 빛에 튄 비율
    max_range_m: float = 0.30
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))

    def mount(self, ctwd_m: float) -> np.ndarray:
        """토치 TCP → 센서. 센서 x = 진행 방향, z = 모재 쪽."""
        a = np.radians(self.bracket_deg)
        T = np.eye(4)
        T[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
        T[:3, 3] = T[:3, 0] * self.lookahead_m + [0, 0, ctwd_m - self.height_m]
        T[:3, :3] = T[:3, :3] @ rot_axis(np.array([0, 1.0, 0]), -np.radians(self.lean_deg))
        return T

    def read(self, world, sensor_world: np.ndarray) -> np.ndarray:
        """단면 점 (M,2) [mm]: (센서 y, 센서 z)."""
        a = np.radians(np.linspace(-self.fov_deg, self.fov_deg, self.rays))
        local = np.column_stack([np.sin(a), np.cos(a)])
        dirs = local @ sensor_world[:3, 1:3].T
        r = world.cast(sensor_world[:3, 3], dirs) * 1000
        r = r + self.rng.normal(0, self.noise_mm, len(r))
        bad = self.rng.random(len(r)) < self.outlier
        r[bad] += self.rng.uniform(-15, 15, int(bad.sum()))
        ok = np.isfinite(r) & (r < self.max_range_m * 1000) & (self.rng.random(len(r)) >= self.dropout)
        return local[ok] * r[ok, None]


    def info(self) -> dict:
        """용접 기록에 남길 센서 정보."""
        return {}


def _ransac_line(y, z, rng, tol, slope_ok=None, trials: int = 60):
    """z = a·y + b. 반환: (a, b, 안쪽 점 수) 또는 None."""
    if len(y) < 4:
        return None
    i, j = rng.integers(0, len(y), (2, trials))
    with np.errstate(divide="ignore", invalid="ignore"):
        a = (z[j] - z[i]) / (y[j] - y[i])
    good = np.isfinite(a)
    if slope_ok is not None:
        good &= slope_ok(a)
    if not good.any():
        return None
    a = a[good]; b = z[i[good]] - a * y[i[good]]
    # 세로 거리가 아니라 직선까지의 수직 거리로 잰다 (경사면은 기울기가 크다)
    dist = np.abs(a[:, None] * y + b[:, None] - z) / np.sqrt(1 + a[:, None] ** 2)
    inl = dist[np.argmax((dist < tol).sum(1))] < tol
    if inl.sum() < 4:
        return None
    # 안쪽 점들로 직교 회귀
    c = np.array([y[inl].mean(), z[inl].mean()])
    v = np.linalg.svd(np.column_stack([y[inl], z[inl]]) - c, full_matrices=False)[2][0]
    if abs(v[0]) < 1e-9:
        return None
    return v[1] / v[0], c[1] - v[1] / v[0] * c[0], int(inl.sum())


WIDTH_TOL = 0.08                       # 찾은 홈 폭과, 두 벽에서 잰 각으로 센 기대 폭의 허용 차이 (2026-12-20 사람 승인, DECISIONS.md). 얕은 홈은 벽이 짧아 각을 못 재므로 WPS 의 각(처음 훑어 잰 값)을 쓴다
WALL_BAND = (0.08, 0.85)                # 경사면 직선을 맞출 깊이 (판 두께의 몫). shortcut: BAM 시편 5개와 합성 시험으로 고른 값 (TASKS T26), 다른 홈을 보면 다시 정한다
ANGLE_TOL_DEG = 8.0                    # 두 벽에서 잰 개선각이 groove 와 이보다 다르면 홈이 아니다 (BAM 실물 5개는 2~6° 작다, T26). shortcut: 실물 5개로 정한 값, 다른 가공 공차의 홈을 보면 다시 정한다


def stretch(sensor_x: np.ndarray, normal: np.ndarray, lateral: np.ndarray) -> float:
    """레이저 평면이 홈을 비스듬히 자르면 폭이 이만큼 늘어나 보인다. sensor_x: 레이저 평면의 법선. 팔이 닿게 토치를 돌려서 실제로 30도 가까이 비스듬하다."""
    across = np.cross(sensor_x, normal)
    return float(np.linalg.norm(across) / max(abs(np.dot(across, lateral)), 1e-6))


SHALLOW_MM = 4.5                       # 홈이 이보다 얕게 남으면 벽에 놓인 레이저 점이 몇 개뿐이라 기울기는 맞추지 않고 도면 값을 쓴다
SHALLOW_FRAC = 0.25                    # 두꺼운 판은 판 두께의 이 몫까지 얕은 홈으로 본다: 짧은 벽을 판 두께만큼 이어 만나는 깊이를 보면 틀린다 (BAM 30 mm 판, 남은 깊이 6.6 mm 에서 73줄 중 25줄을 버렸다, T26)


def _shallow(groove: VGroove) -> float:
    return max(SHALLOW_MM, SHALLOW_FRAC * groove.depth_mm)


def _runs(idx: np.ndarray, u: np.ndarray, every: np.ndarray) -> list[np.ndarray]:
    """홈 안의 점들(u 순서)을 홈이 아닌 점이 끼어든 자리에서 끊는다. every: 모든 점의 옆 위치 (정렬됨)."""
    inside = np.searchsorted(every, u[idx[1:]]) - np.searchsorted(every, u[idx[:-1]]) - 1       # 이웃한 두 점 사이에 있는, 홈이 아닌 점의 수
    return np.split(idx, np.flatnonzero((np.diff(u[idx]) > 2.0) & (inside > 0)) + 1)            # 사이가 텅 빈 틈은 레이저가 바닥을 스쳐 지나간 것 (기둥 모서리)


HILO_MM = 3.0                          # 두 판의 높이 차(고저차)를 이만큼까지 판으로 본다. 더 높은 것은 판 위의 물체다 (BAM WID631: 1.2 mm, 판 위 물체 5~12 mm)


def _two_plates(u: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """두 판의 높이가 다르면 (고저차) 판 윗면 직선이 두 판에 비스듬히 걸쳐 맞는다. 시야 양쪽 30 % 에서 판을 따로 맞춰, 홈 자리에서 0.3~HILO_MM 어긋나 있으면
    홈 가운데를 경계로 판마다 깊이를 다시 잰다. 두 판보다 깊은 홈이 그 사이에 있을 때만: 시야 끝에 걸린 홈의 바닥을 낮은 판으로 보지 않는다."""
    rng = np.random.default_rng(0)                                         # 부른 쪽의 난수 흐름을 건드리지 않는다
    lo, hi = np.percentile(u, [30, 70])
    L, R = (_ransac_line(u[m], depth[m], rng, 0.25, slope_ok=lambda a: np.abs(a) < 0.05) for m in (u < lo, u > hi))
    if L is None or R is None or min(L[2], R[2]) < 0.1 * len(u):
        return depth
    dL, dR = depth - (L[0] * u + L[1]), depth - (R[0] * u + R[1])
    if not 0.3 < abs((L[0] - R[0]) * (lo + hi) / 2 + L[1] - R[1]) < HILO_MM:
        return depth
    groove = np.minimum(dL, dR) > 0.3
    if groove.sum() < 8 or not lo < np.median(u[groove]) < hi:
        return depth
    return np.where(u < np.median(u[groove]), dL, dR)


def _shallow_edges(u: np.ndarray, depth: np.ndarray, groove: VGroove, wide: float, more_gap: float):
    """거의 다 채운 홈의 두 윗모서리 자리 (판 면을 따라 잰 u)와 남은 깊이. 벽의 점마다 도면 기울기로 되짚어 중앙값을 쓴다. 없으면 None."""
    idx = np.flatnonzero((depth > 0.3) & (depth < _shallow(groove) + 1.0))
    if len(idx) < 8:
        return None
    idx, W, t = idx[np.argsort(u[idx])], groove.width(groove.depth_mm) * wide, groove._tan * wide
    runs = [r for r in _runs(idx, u, np.sort(u)) if len(r) >= 8 and 0.6 * W < np.ptp(u[r]) < 1.2 * (W + more_gap * wide)]
    if not runs:
        return None
    r = max(runs, key=len)
    floor, mid = np.median(depth[r]), (u[r[0]] + u[r[-1]]) / 2
    if floor < 0.5:
        return None
    out = []
    for sg, half in ((1, r[u[r] < mid]), (-1, r[u[r] >= mid][::-1])):
        wall = half[depth[half] < 0.85 * floor]
        wall = wall[np.abs(u[wall] - u[half[0]]) < floor * t + 0.5]         # 가운데에서 튄 점은 벽이 아니다
        out.append(np.median((u - sg * depth * t)[wall if len(wall) else half[:1]]))
    flat = u[np.abs(depth) < 0.3]
    if min((flat < out[0]).sum(), (flat > out[1]).sum()) < 8:               # 양쪽에 판이 보이지 않으면 시야 끝의 잡음을 홈으로 본 것일 수 있다
        return None
    return *out, floor


def find_groove(prof: np.ndarray, groove: VGroove, rng: np.random.Generator, wide: float = 1.0, more_gap: float = 0.0, section: np.ndarray | None = None) -> np.ndarray | None:
    """단면 점에서 홈 중심선이 판재 윗면과 만나는 점, 루트 간격, 남은 깊이, 개선각 (y, z, 틈, 깊이 [mm], 각 [도]). 깊이는 얕게 남았을 때만, 각은 두 벽이 보일 때만 잰다 (아니면 nan).
    틈은 groove 의 개선각으로 계산한다 → 실제 각이 도면과 다르면 틀린다. 처음 훑을 때 잰 각으로 WPS 를 고친다 (workflow.plan_fill). 홈으로 볼 근거가 부족하면 None. wide: 비스듬히 봐서 늘어난 배율 (stretch).

    more_gap: 틈이 groove 의 값보다 이만큼까지 더 넓을 수 있다 (아직 재지 않았을 때). 윗면 폭에서 도면 폭을 뺀 것이 틈이다.
    section: 센서 (y, z) → 이음 단면 (옆, 깊이) 의 2x2 변환. 레이저 면이 진행 방향으로도 기울면 깊이가 늘어나 보여 벽이 가팔라진다 → 각을 잴 때만 쓴다. 없으면 옆만 wide 로 되돌린다.

    바닥(경사면 교점)을 바로 쓰지 않는 이유: 앞 패스가 홈을 채우면 경사면이 조금만 보여 외삽 오차가 크다.
    """
    if len(prof) < 50:
        return None
    y, z = prof.T
    top = _ransac_line(y, z, rng, 0.25, slope_ok=lambda a: np.abs(a) < 1.0)
    if top is None or top[2] < 0.3 * len(y):
        return None
    depth = (z - (top[0] * y + top[1])) / np.sqrt(1 + top[0] ** 2)          # 판재 면에서 안쪽으로 깊이
    D, W = groove.depth_mm, groove.width(groove.depth_mm) * wide
    low = depth[(depth > 0.3) & (depth < 1.3 * D)]
    if len(low) >= 8 and np.percentile(low, 80) < _shallow(groove):
        c = np.sqrt(1 + top[0] ** 2)
        u = (y + top[0] * (z - top[1])) / c
        edge = _shallow_edges(u, _two_plates(u, depth), groove, wide, more_gap)
        if edge is None or not -WIDTH_TOL * W <= edge[1] - edge[0] - W <= WIDTH_TOL * W + more_gap * wide:
            return None
        y0 = (edge[0] + edge[1]) / 2 / c
        return np.array([y0, top[0] * y0 + top[1], groove.gap_mm + (edge[1] - edge[0] - W) / wide, edge[2], np.nan])
    idx = np.flatnonzero((depth > 0.08 * D) & (depth < 1.3 * D))
    if len(idx) < 8:
        return None
    runs = _runs(idx[np.argsort(y[idx])], y, np.sort(y))
    runs = [r for r in runs if len(r) >= 8 and 0.4 * W < np.ptp(y[r]) < 1.8 * (W + more_gap * wide)]
    if not runs:
        return None
    r = max(runs, key=len)
    mid = (y[r[0]] + y[r[-1]]) / 2
    keep = r[(depth[r] > WALL_BAND[0] * D) & (depth[r] < WALL_BAND[1] * D)]     # 윗모서리의 둥근 곳과 바닥(틈·받침의 반사)을 빼야 각이 안 치우친다 (BAM 5개: +0.3~2.8° → ±0.4°, T26)
    lo, hi = keep[y[keep] < mid], keep[y[keep] >= mid]
    left = _ransac_line(y[lo], z[lo], rng, 0.2, slope_ok=lambda a: a > 0.7)     # z 는 모재 쪽이 +
    right = _ransac_line(y[hi], z[hi], rng, 0.2, slope_ok=lambda a: a < -0.7)
    if left is None or right is None:
        return None
    edge = [(top[1] - ln[1]) / (ln[0] - top[0]) for ln in (left, right)]
    M = np.diag([1.0 / wide, 1.0]) if section is None else section
    a, b = M @ [1.0, left[0]], M @ [-1.0, -right[0]]                                # 두 벽을 따라 내려가는 방향 (이음 단면)
    angle = float(np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1.0, 1.0))))
    width = (edge[1] - edge[0]) * np.sqrt(1 + top[0] ** 2)
    Ws = W
    if np.ptp(depth[r]) > 0.5 * D:                                          # 벽이 길게 보일 때만 잰 각을 믿는다. 짧으면 (쌓는 중간) WPS 의 각: 처음 훑어 잰 값이 이미 들어 있다
        if abs(angle - groove.angle_deg) > ANGLE_TOL_DEG:                  # 두 벽이 도면 각과 이만큼 다르면 엉뚱한 선을 경사면으로 잡은 것이다
            return None
        Ws = replace(groove, angle_deg=angle).width(D) * wide               # 잰 각으로 센 기대 폭: 실물 홈은 각이 2~6° 작다 (BAM 5개, T26)
    if not -WIDTH_TOL * Ws <= width - Ws <= WIDTH_TOL * Ws + more_gap * wide:   # 폭이 잰 각의 홈과 다르면 엉뚱한 선을 경사면으로 잡은 것이다
        return None
    over = width - W
    gap = groove.gap_mm + over / wide                                       # 틈은 groove 의 각으로 센다: 잰 각으로 다시 세는 것은 workflow._bevel
    y0 = (right[1] - left[1]) / (left[0] - right[0])
    d0 = (left[0] * y0 + left[1] - (top[0] * y0 + top[1])) / np.sqrt(1 + top[0] ** 2) - max(gap, 0.0) / (2 * groove._tan)
    if not 0.6 * D < d0 < 1.6 * D:                                          # 경사면을 이어 만나는 깊이가 홈 모양과 많이 다르면 홈이 아니다
        return None
    y0 = sum(edge) / 2
    return np.array([y0, top[1] + top[0] * y0, gap, np.nan, angle])


# --------------------------------------------------------------------------- 추적
class SeamTracker:
    """BIM 용접선 기준 (옆, 법선) 차이를 추정한다.

    지금 본 앞쪽 지점의 차이를 그대로 토치에 쓰되, 용접선이 비스듬히 놓인 만큼(slope)만 되돌린다.
    → 베이스가 흔들려도 그 순간의 흔들림이 바로 반영된다. 기울기는 지나온 구간의 회귀로 구한다.
    """

    LOST_AFTER = 20                    # 연속으로 이만큼 못 보면 놓친 것으로 본다
    JUMP_M = 0.0008                    # 한 번에 이보다 크게 바뀐 측정은 튄 값으로 보고 버린다
    JUMP_OK = 3                        # 단, 연속으로 이만큼 같은 쪽이면 실제 변화로 받아들인다
    CLOSES = (-1.0, 3.0)               # 용접하는 동안 틈이 벌어지거나(-) 좁아졌다고(+) 믿어 줄 범위 [mm] (가정값). 넘으면 폭이 안 맞아 홈을 놓친 것으로 멈추고 사람에게 간다
    PACE = 0.25                        # 휜 이음에서 이음 방향 자리가 바로잡혔을 때, 용접 속도를 이 비율까지만 바꿔 따라잡는다 (가정값)

    def __init__(self, groove: VGroove, world, sensor: LaserLine | None = None, window_m: float = 0.06):
        self.groove, self.world = groove, world
        self.sensor = sensor or LaserLine()
        self.window_m = window_m
        self.more_gap, self.wps, self.closed, self.gaps = 0.0, None, 0.0, []      # closed: 처음 잰 틈에서 지금까지 좁아진 양 [mm]
        self.reset()

    def expect(self, wps) -> None:
        """이번에 볼 홈. 틈을 이미 쟀으면 그 폭만 홈으로 인정하고, 아직이면 WPS 가 허용한 틈보다 조금 넓은 것까지 본다 (너무 넓다고 말해 주려면 재야 한다)."""
        g = groove_of(wps)
        if wps.gap_mm is None:                                             # 새 구간을 재기 전
            self.closed = 0.0
        self.wps = wps if wps.gap_mm is not None else None
        self.groove = replace(self.groove, gap_mm=0.0 if g is None else g.gap_mm, angle_deg=self.groove.angle_deg if g is None else g.angle_deg)
        self.more_gap = 0.0 if wps.root_gap_mm is None or wps.gap_mm is not None else wps.root_gap_mm.hi + 3.0

    def _expected(self, seam: Seam, p: np.ndarray) -> VGroove:
        return self.groove if self.wps is None else replace(self.groove, gap_mm=max(float(groove_of(self.wps, seam_frame(seam, p)[0] * 1000).gap_mm) - self.closed, 0.0))

    def narrowed(self) -> float:
        """처음 잰 틈에서 지금까지 좁아진 양 [mm]. 층을 쌓을 때마다 쇳물이 식으며 두 판이 당겨진다 → 다음 층에서는 지난 층에서 본 만큼 좁은 홈을 찾는다."""
        if self.wps is not None and len(self.gaps) >= 50:
            s, gap, _ = np.array(self.gaps).T
            self.closed = float(np.clip(np.median(groove_of(self.wps, s * 1000).gap_mm - gap), *self.CLOSES))
        return self.closed

    def reset(self):
        self.narrowed()
        self.offset = None             # 최근 관측 (옆, 법선) [m]
        self.slope = np.zeros(2)
        self.hist: list[tuple[float, np.ndarray]] = []
        self.gaps: list[tuple[float, float, float]] = []      # (구간 시작에서 잰 용접선 위치 [m], 루트 간격 [mm], 남은 깊이 [mm])
        self.angles: list[float] = []                          # 벽 기울기로 잰 개선각 [도] (두 벽이 보인 단면만)
        self.s_seen = 0.0
        self.fit, self._turn, self.seen = np.eye(4), np.zeros(3), np.zeros((0, 3))      # 휜 이음: 계획 → 실제로 옮기는 자리맞춤과 그 회전벡터, 지금까지 본 홈 중심 (윗면 높이) 점들
        self.pacing, self._at = False, None       # 휜 이음: 빠르기를 묶어 둘 것인가, (지난번 토치가 있던 실제 홈 자리, 그때의 계획 위치)
        self.reads = self.misses = self._streak = self._jumps = 0
        self.last_profile = None       # 화면 표시용 (월드 좌표 점들)

    def observe(self, tool_world: np.ndarray, tool_believed: np.ndarray, seam: Seam, ctwd_m: float) -> bool:
        """tool_world: 실제 토치 자세(레이저가 닿는 곳을 정함), tool_believed: 로봇이 아는 토치 자세."""
        M = self.sensor.mount(ctwd_m)
        S = tool_world @ M
        part, curved, seam = seam, seam.normals is not None, seam if seam.normals is None else seam.whole or seam
        prof = self.sensor.read(self.world, S)
        self.last_profile = S[:3, 3] + (prof / 1000) @ S[:3, 1:3].T
        B = tool_believed @ M
        self.reads += 1
        if curved:
            return self._see_curved(B[:3, 3] + (prof / 1000) @ B[:3, 1:3].T, seam, part) if len(prof) else self._miss()
        _, _, tan, lat = seam_frame(seam, B[:3, 3] + B[:3, 2] * self.sensor.height_m)
        n = np.cross(tan, lat)
        center = find_groove(prof, self._expected(seam, B[:3, 3] + B[:3, 2] * self.sensor.height_m), self.sensor.rng,
                             stretch(B[:3, 0], n, lat), self.more_gap, section=np.array([[B[:3, 1] @ lat, B[:3, 2] @ lat], [B[:3, 1] @ n, B[:3, 2] @ n]]))
        if center is None:
            return self._miss()
        top = B[:3, 3] + B[:3, 1:3] @ (center[:2] / 1000)
        up = seam.normal(seam_frame(seam, top)[0])
        p, h = top - up * self.groove.depth_mm / 1000, 0.0                 # 윗면 → 바닥선
        for _ in range(3):                                                 # p = BIM 위의 점 + 옆 + h·법선. 휜 이음은 법선이 접선과 직각이 아니다
            s, q, tan, lat = seam_frame(seam, p - h * up)
            n, up = np.cross(tan, lat), seam.normal(s)
            h = np.dot(p - q, n) / np.dot(up, n)
        seen = np.array([np.dot(p - q, lat), h])
        if self.offset is not None:
            jump = np.linalg.norm(seen - self.offset - self.slope * (s - self.s_seen))
            self._jumps = self._jumps + 1 if jump > self.JUMP_M else 0
            if 0 < self._jumps < self.JUMP_OK:
                return self._miss()
        self._streak = self._jumps = 0
        self.offset = seen
        self.s_seen = s
        self.hist.append((s, self.offset))
        self.gaps.append((s, center[2], center[3]))
        self.angles.append(center[4])
        self._fit_slope()
        return True

    def _see_curved(self, line: np.ndarray, seam: Seam, part: Seam) -> bool:
        """휜 이음(배관·기둥 모서리). line: 레이저가 닿은 점들 (로봇이 아는 월드 좌표).

        법선이 빨리 돌아서 '옆·높이 차이 + 기울기'로는 35 mm 앞의 값을 되돌릴 수 없다. 이음 전체를 단단한 한 덩어리로 보고,
        본 점들에 겹치게 옮기고 돌린다(fit). 그러고도 남은 차이(offset)는 그 순간의 흔들림으로 보고 바로 더한다."""
        P = (line - self.fit[:3, 3]) @ self.fit[:3, :3]                        # 계획 좌표로 되돌려 단면 (옆, 높이) 로 편다
        q, lat, n = _nearest(seam, P)
        y, h = np.einsum("ij,ij->i", P - q, lat) * 1000, np.einsum("ij,ij->i", P - q, n) * 1000
        center = find_groove(np.column_stack([y, -h]), self._expected(part, np.median(q, axis=0)), self.sensor.rng, more_gap=self.more_gap)
        if center is None:
            return self._miss()
        near = np.abs(h + center[1]) < 1.0                                     # 윗면에 닿은 점들이 있는 자리
        q, lat, n = (v[0] for v in _nearest(seam, np.median(q[near], axis=0)[None]))
        # 윗면의 점을 그대로 남긴다. 바닥 점은 맞춤의 법선으로 12 mm 내려가야 나와서, 맞춤이 틀리면 같이 틀리고 서로 밀어 준다
        top = self.fit[:3, :3] @ (q + (center[0] * lat - center[1] * n) / 1000) + self.fit[:3, 3]
        left = self._left(top, seam)
        if self.offset is not None:
            self._jumps = self._jumps + 1 if np.linalg.norm(left - self.offset) > self.JUMP_M else 0
            if 0 < self._jumps < self.JUMP_OK:
                return self._miss()
        self._streak = self._jumps = 0
        if not len(self.seen) or np.linalg.norm(self.seen - top, axis=1).min() > 0.002:          # 2 mm 마다 한 점
            self.seen = np.vstack([self.seen, top])
            self._fit_rigid(seam)
            left = self._left(top, seam)
        self.offset = left
        self.gaps.append((seam_frame(part, q)[0], center[2], center[3]))
        self.angles.append(center[4])
        return True

    def _left(self, top: np.ndarray, seam: Seam) -> np.ndarray:
        """자리맞춤을 하고도 남은 (옆, 법선) 차이 [m]."""
        p = (top - self.fit[:3, 3]) @ self.fit[:3, :3]
        q, lat, n = (v[0] for v in _nearest(seam, p[None]))
        return np.array([np.dot(p - q, lat), np.dot(p - q, n) - self.groove.depth_mm / 1000])

    def _fit_rigid(self, seam: Seam):
        """본 점들이 이음 위에 오게 하는 이동·회전. 앞서 찾은 답에서 이어서 풀고, 아직 안 보이는 방향은 작게 남는다.

        평평한 면만 본 동안에는 면을 따라 얼마나 밀렸는지 알 수 없고, 모서리가 계획보다 일찍 나와도 그 자리의 기울기에는 나타나지 않는다.
        → 남은 차이가 크면 이음 방향으로 옮긴 자리에서도 풀어 보고 가장 잘 맞는 것을 고른다.
        평평한 면에서는 어디로 옮겨도 비슷하게 맞아서 답이 잡음을 따라 오간다. 토치가 따라 뛰지 않게 막는 것은 _paced 다."""
        c = self.seen.mean(axis=0)
        x = np.concatenate([self.fit[:3, 3] - c + self.fit[:3, :3] @ c, self._turn])
        x, cost, worst = self._solve_fit(seam, x, c)
        if worst > 0.0002:
            last = (self.seen[-1] - self.fit[:3, 3]) @ self.fit[:3, :3]
            along = np.append(self.fit[:3, :3] @ seam_frame(seam, last)[2], np.zeros(3))
            x, cost, worst = min([(x, cost, worst), *(self._solve_fit(seam, x + d * along, c) for d in np.arange(-0.04, 0.041, 0.01) if abs(d) > 1e-6)],
                                 key=lambda out: out[1])
        R = _rotation(x[3:])
        self.fit, self._turn = np.eye(4), x[3:]
        self.fit[:3, :3], self.fit[:3, 3] = R, c + x[:3] - R @ c

    def _solve_fit(self, seam: Seam, x: np.ndarray, c: np.ndarray):
        """가우스-뉴턴. x: (이동, 회전벡터), c 둘레로 돈다. 반환: (답, 비용, 가장 안 맞는 점의 차이 [m])."""
        prior = np.array([1 / 0.05] * 3 + [1 / 0.02] * 3) * 1e-4          # 측정 0.1 mm 에 견준 현장 오차의 크기: 50 mm, 0.02 rad
        depth = np.repeat([0.0, self.groove.depth_mm / 1000], len(self.seen))
        for k in range(9):
            P = (self.seen - c - x[:3]) @ _rotation(x[3:]) + c            # 본 점을 계획 좌표로 되돌린 것
            q, lat, n = _nearest(seam, P)
            r = np.concatenate([np.einsum("ij,ij->i", P - q, v) for v in (lat, n)]) - depth
            if k == 8:
                break
            J = np.vstack([np.hstack([v, np.cross(P - c, v)]) for v in (lat, n)])
            step = np.linalg.solve(J.T @ J + np.diag(prior ** 2), J.T @ r - prior ** 2 * x)
            x = x + step
        return x, r @ r + (prior * x) @ (prior * x), np.abs(r).max()

    def _miss(self) -> bool:
        self.misses += 1
        self._streak += 1
        if self.offset is not None and self._streak >= self.LOST_AFTER:
            raise SeamNotFound(f"레이저가 홈을 놓침 (연속 {self._streak}회)")
        return False

    def _fit_slope(self):
        s = np.array([h[0] for h in self.hist])
        keep = s > s[-1] - self.window_m
        if np.ptp(s[keep]) < 0.015:
            return                                                         # 구간이 짧으면 앞서 구한 기울기를 유지
        d = np.array([h[1] for h in self.hist])[keep]
        self.slope = np.polyfit(s[keep], d, 1)[0]

    def correct(self, pose: np.ndarray, seam: Seam, ctwd_m: float) -> np.ndarray:
        """BIM 기준 토치 목표 → 실제 홈 기준 목표."""
        if self.offset is None:
            return pose
        if seam.normals is not None:
            if self.pacing:
                pose = self._paced(pose, seam.whole or seam, ctwd_m)
            out = self.fit @ pose
            _, lat, n = (v[0] for v in _nearest(seam.whole or seam, (pose[:3, 3] + pose[:3, 2] * ctwd_m)[None]))
            out[:3, 3] += self.fit[:3, :3] @ (self.offset[0] * lat + self.offset[1] * n)
            return out
        s, _, _, lat = seam_frame(seam, pose[:3, 3] + pose[:3, 2] * ctwd_m)
        d = self.offset + self.slope * (s - self.s_seen)
        out = pose.copy()
        out[:3, 3] += d[0] * lat + d[1] * seam.normal(s)
        return out

    def _paced(self, pose: np.ndarray, seam: Seam, ctwd_m: float) -> np.ndarray:
        """자리맞춤이 이음 방향으로 바뀌어도 토치는 뛰지 않는다: 있던 자리에서 이어서 가며 빠르기만 조금 바꿔 따라잡는다."""
        L, ring = seam.length, seam.ring
        wrap = lambda d: (d + L / 2) % L - L / 2 if ring else d               # noqa: E731
        s = to = seam_frame(seam, pose[:3, 3] + pose[:3, 2] * ctwd_m)[0]
        if self._at is not None:
            p, s0 = self._at
            was, ds = seam_frame(seam, (p - self.fit[:3, 3]) @ self.fit[:3, :3])[0], wrap(s - s0)
            to = was + ds + np.clip(wrap(s - was) - ds, -self.PACE * abs(ds), self.PACE * abs(ds))
            to = to % L if ring else to
        a, b = _frame(seam, s), _frame(seam, to)
        self._at = self.fit[:3, :3] @ b[:3, 3] + self.fit[:3, 3], s
        return b @ np.linalg.inv(a) @ pose

    def stats(self) -> dict:
        o = np.zeros(2) if self.offset is None else self.offset * 1000
        return {"laser_reads": self.reads, "laser_misses": self.misses,
                "offset_lateral_mm": round(float(o[0]), 3), "offset_normal_mm": round(float(o[1]), 3)} | self.sensor.info()
