"""용접 장면 효과: 자라는 비드, 식어 가는 색, 아크 빛, 불꽃.

실행기의 on_frame 에 WeldFX.update 를 건다 (실시간 실행과 replay 가 같은 코드를 쓴다).
비드의 위치·높이는 기록된 아크 점과 WPS 용착량에서 나온다.
불꽃 개수·아크 깜빡임·비드 물결은 보기용이며 품질 판정에 쓰지 않는다.
"""

from __future__ import annotations

from collections import deque
from dataclasses import replace

import numpy as np

from ..bead import bead_cross_section, laid_levels, pass_levels
from ..bead_check import dent
from ..executor import BURR_M, GRIND
from ..groove import groove_of
from ..heat import glow_rgb, weld_temperature
from ..sensor import seam_frame

ROW_MM = 0.25                 # 비드 메시의 진행 방향 간격
COLS = 17                     # 비드 메시의 폭 방향 점 수
POOL_MM = 5.0                 # 용융풀 길이: 이 거리에 걸쳐 이전 높이 → 채운 높이
HOT_S = 30.0                  # 이보다 오래된 줄은 색을 다시 계산하지 않는다


def emissive_material(stage, path: str, rgb, diffuse=(0, 0, 0)):
    from pxr import Gf, Sdf, UsdShade
    m = UsdShade.Material.Define(stage, path)
    s = UsdShade.Shader.Define(stage, path + "/pbr")
    s.CreateIdAttr("UsdPreviewSurface")
    s.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float, diffuse)))
    s.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float, rgb)))
    m.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), "surface")
    return m


def _bead_material(stage, path: str):
    """발광색을 정점 값(primvars:heat)에서 읽는 금속 재질."""
    from pxr import Gf, Sdf, UsdShade
    m = UsdShade.Material.Define(stage, path)
    r = UsdShade.Shader.Define(stage, path + "/heat")
    r.CreateIdAttr("UsdPrimvarReader_float3")
    r.CreateInput("varname", Sdf.ValueTypeNames.String).Set("heat")
    r.CreateOutput("result", Sdf.ValueTypeNames.Float3)
    s = UsdShade.Shader.Define(stage, path + "/pbr")
    s.CreateIdAttr("UsdPreviewSurface")
    s.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.30, 0.29, 0.28))
    s.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.8)
    s.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.42)
    s.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(r.ConnectableAPI(), "result")
    m.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), "surface")
    return m


class BeadMesh:
    """한 패스의 비드 표면. 아크가 지나간 자리에 단면 한 줄씩 붙는다."""

    def __init__(self, stage, path: str, wps, pass_index: int, normal, material, glow: float, cols: int = COLS):
        from pxr import UsdGeom, UsdShade
        self.cols, self.dents = cols, []                                # dents: 표면 결함 (종류, 크기 mm, 용접선 위치 mm, 옆 위치 -1~1)
        self.melt_yield = 1.0                                           # 실제 용착 효율: 1 이 아니면 쌓인 만큼만 그린다 (틈을 재고 용접한 것만)
        self.tuck = 0.0                                                 # 가장자리를 홈 벽 속으로 밀어 넣는 폭 [mm]: 토치가 조금 밀려도 벽과의 사이에 틈이 보이지 않는다
        self.wps, self.n, self.glow = wps, np.asarray(normal, float), glow
        self.p, self.l0, self.l1 = pass_index, *pass_levels(wps, pass_index)        # 틈이 자리마다 다르면 _shape 가 줄마다의 값으로 바꾼다
        self.groove = groove_of(wps)
        self.width_mm = bead_cross_section(wps)[0]
        self.hi = wps.heat_input()
        f = wps.weaving.frequency_hz if wps.weaving.pattern != "none" else 0.0
        self.pitch = wps.travel_speed_mm_s / f if f else 2.0            # 물결 간격 = 위빙 한 번에 간 거리
        self.rng = np.random.default_rng(pass_index)
        self.c, self.side, self.up, self.s, self.born, self.rough = [], [], [], [], [], []      # up: 줄마다의 면 법선 (기둥 모서리에서 돈다)
        self.at: list[float] = []                                       # 줄마다의 용접선 위치 [mm]
        self.cap: list[float] = []                                      # 그라인딩 뒤 남은 높이 [mm] (안 갈았으면 inf)
        self.done = False                                               # 아크가 꺼졌다: 끝의 웅덩이를 메운 모양으로 (판정에 쓰는 비드 모델에도 끝의 패임이 없다)
        self.drawn = -np.inf                                            # 마지막으로 그린 시각
        self.mesh = UsdGeom.Mesh.Define(stage, path)
        self.mesh.CreateSubdivisionSchemeAttr("none")
        self.mesh.CreateDoubleSidedAttr(True)
        self.mesh.SetNormalsInterpolation("vertex")
        self.heat = UsdGeom.PrimvarsAPI(self.mesh).CreatePrimvar("heat", _types().Float3Array, "vertex")
        UsdShade.MaterialBindingAPI.Apply(self.mesh.GetPrim()).Bind(material)

    def _shape(self, at=slice(None)):
        """줄마다의 (홈, 쌓기 전 높이, 쌓은 뒤 높이): 틈을 재고 용접했으면 자리마다 다르다."""
        if self.wps.gap_mm is None:
            return self.groove, self.l0, self.l1
        s = np.array(self.at)[at]
        return groove_of(self.wps, s), *pass_levels(self.wps, self.p, s)

    def add_row(self, center, tangent, t: float, normal=None, at_mm: float = 0.0):
        """center: 비드 중심선 위의 점 (이 패스를 쌓기 전 높이에 있음) [m]. at_mm: 용접선 위치."""
        s = 0.0 if not self.c else self.s[-1] + 1000 * float(np.linalg.norm(center - self.c[-1]))
        self.at.append(at_mm)
        self.c.append(np.array(center))
        self.up.append(self.n if normal is None else normal)
        self.side.append(np.cross(self.up[-1], tangent))
        self.s.append(s)
        self.born.append(t)
        self.cap.append(np.inf)
        k = self.rng.normal(0, 0.006, self.cols)                        # 잔 요철: 앞줄과 이어지게
        self.rough.append(k if not self.rough else 0.93 * self.rough[-1] + k)

    def grind(self, tip, tangent) -> bool:
        """버 끝 tip 이 지나간 자리를 그 높이까지 깎는다. 깎인 줄이 있으면 True."""
        if not self.c:
            return False
        d = (np.array(self.c) - tip) @ tangent * 1000
        hit = np.flatnonzero(np.abs(d) < BURR_M * 1000)
        _, l0, l1 = self._shape(hit)
        h = l0 - np.einsum("ij,ij->i", np.array(self.c)[hit] - tip, np.array(self.up)[hit]) * 1000       # 용접선에서 잰 버 끝 높이
        cut = [i for i, x, top in zip(hit, h, np.broadcast_to(l1, len(hit))) if x < min(self.cap[i], top)]
        for i, x in zip(hit, h):
            self.cap[i] = min(self.cap[i], max(x, 0.0))
        if cut:
            self.drawn = -np.inf
        return bool(cut)

    def stale(self) -> bool:
        """모양이나 색이 마지막으로 그린 뒤에 바뀔 수 있는가 (다 식은 뒤에 한 번 그렸으면 아니다). 컷 사이를 건너뛰어도 옛 모양이 남지 않는다."""
        return len(self.c) > 1 and self.drawn - self.born[-1] < HOT_S

    def refresh(self, t: float):
        from pxr import Vt
        if len(self.c) < 2:
            return
        self.drawn = t
        c, side, up, s, born = map(np.array, (self.c, self.side, self.up, self.s, self.born))
        u = np.linspace(-1, 1, self.cols)[None, :]
        x = np.clip((s[-1] - s) / POOL_MM, float(self.done), 1)[:, None]
        fill = x * x * (3 - 2 * x)                                       # 풀 앞쪽에서 0 → 채움 1
        solid = np.clip((s[-1] - s[:, None] - POOL_MM) / 3.0, 0, 1)      # 굳은 뒤에만 물결이 남는다
        groove, l0, l1 = self._shape()
        low = l0                                                         # 중심선(c)은 계획한 높이 l0 에 있고, 쇳물은 실제로 쌓인 높이 low 에서 시작한다
        if self.wps.gap_mm is not None:
            if self.melt_yield != 1.0:
                low, l1 = laid_levels(self.wps, self.p, np.array(self.at), self.melt_yield)
            groove, l0, l1, low = replace(groove, gap_mm=groove.gap_mm[:, None]), l0[:, None], l1[:, None], low[:, None]
        level = low + (l1 - low) * fill
        cap = np.array(self.cap)[:, None]
        left = (cap >= level).astype(float)                              # 갈린 줄은 봉긋함·물결 없이 평평하다
        level = np.minimum(level, cap)
        half = (np.full_like(level, self.width_mm / 2) if self.groove is None
                else np.maximum(groove.width(np.minimum(level, groove.depth_mm)) / 2, 0.3))
        edge, half = half, half + self.tuck
        ph = 2 * np.pi * (s[:, None] / self.pitch + 0.55 * u ** 2)         # 초승달 모양 물결, 뒤쪽이 가파르다
        ripple = 0.085 * (np.sin(ph) - 0.4 * np.sin(2 * ph)) + np.array(self.rough)
        crown = 0.5 if self.groove is not None else (self.l1 - self.l0)
        z = level + left * (fill * crown * (1 - u ** 2) + solid * ripple * (1 - u ** 4))
        if self.groove is None:
            z -= fill * crown                                            # 평판 비드: 가장자리가 모재에 닿는다
        self.depths = [dent(k, mm, s[:, None] - a, u * half - b * edge) for k, mm, a, b in self.dents]
        z = z - sum(self.depths)
        P = (c - up * l0 / 1000)[:, None, :] + (
            (u * half)[:, :, None] * side[:, None, :] + z[:, :, None] * up[:, None, :]) / 1000
        self.points, self.seen = P, np.abs(u * half) < edge + 0.2          # seen: 홈 벽 속에 묻히지 않은 점
        dsv, duv = np.gradient(P, axis=0), np.gradient(P, axis=1)
        N = np.cross(dsv, duv)
        N /= np.maximum(np.linalg.norm(N, axis=2, keepdims=True), 1e-12)
        N *= np.sign(np.einsum("ijk,ik->ij", N, up))[:, :, None]
        T = weld_temperature(t - born, self.hi, self.wps.preheat_c)
        heat = (glow_rgb(T) * self.glow)[:, None, :] * (1 - 0.25 * u[:, :, None] ** 2)
        if len(c) != getattr(self, "_rows", 0):
            m = len(c) - 1
            a = (np.arange(m)[:, None] * self.cols + np.arange(self.cols - 1)[None, :]).reshape(-1, 1)
            self.mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(a), 4, np.int32)))
            self.mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(
                (a + np.array([[0, self.cols, self.cols + 1, 1]])).astype(np.int32).reshape(-1)))
            self._rows = len(c)
        f3 = lambda A: Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(A.reshape(-1, 3), np.float32))  # noqa: E731
        self.mesh.GetPointsAttr().Set(f3(P))
        self.mesh.GetNormalsAttr().Set(f3(N))
        self.heat.Set(f3(np.broadcast_to(heat, P.shape)))


def draw_bead(stage, bead, wps, normal, root: str = "/World/bead", dents=()):
    """이미 끝나 식은 비드를 한 번에 그린다 (합성 데이터·정지 장면용). dents: 마지막 패스에 새길 표면 결함. 반환: 마지막 패스의 BeadMesh."""
    from pxr import UsdGeom
    if stage.GetPrimAtPath(root):
        stage.RemovePrim(root)
    UsdGeom.Xform.Define(stage, root)
    mat = _bead_material(stage, f"{root}/mat")
    for p in sorted({s.pass_index for s in bead.segments}):
        m = BeadMesh(stage, f"{root}/bead_{p}", wps, p, normal, mat, 0.0, cols=97 if dents else COLS)
        m.dents, m.tuck = (list(dents), 0.6) if dents and p == wps.passes - 1 else ([], 0.0)
        c = np.array([s.center for s in bead.segments if s.pass_index == p])
        if m.dents:                                                      # 1 mm 간격인 줄을 0.15 mm 로 나눠야 작은 구멍이 새겨진다
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))] * 1000
            c = np.column_stack([np.interp(np.arange(0, s[-1], 0.15), s, x) for x in c.T])
        d = np.gradient(c, axis=0)
        for x, v in zip(c, d / np.linalg.norm(d, axis=1, keepdims=True)):
            m.add_row(x, v, 0.0)
        m.done = True
        m.refresh(HOT_S)
    return m


def _types():
    from pxr import Sdf
    return Sdf.ValueTypeNames


class Sparks:
    """짧게 사는 불티. 중력·공기저항을 받고 판재 면에서 한 번 튄다."""

    def __init__(self, stage, root: str, normal, rng, rate_hz: float = 900.0, cap: int = 900,
                 width_m: float = 1.3e-4, speed: float = 1.0):
        from pxr import UsdGeom, UsdShade
        self.width, self.speed = width_m, speed
        self.n, self.rng, self.rate, self.cap = np.asarray(normal, float), rng, rate_hz, cap
        self.p = np.zeros((0, 3)); self.v = np.zeros((0, 3)); self.life = np.zeros(0); self.age = np.zeros(0)
        self.inst = UsdGeom.PointInstancer.Define(stage, root)
        protos = []
        for i, (temp, gain) in enumerate([(1790, 14.0), (1650, 10.0), (1450, 8.0)]):
            p = f"{root}/proto_{i}"
            cyl = UsdGeom.Cylinder.Define(stage, p)
            cyl.CreateAxisAttr("X"); cyl.CreateHeightAttr(1.0); cyl.CreateRadiusAttr(0.5)
            UsdShade.MaterialBindingAPI.Apply(cyl.GetPrim()).Bind(
                emissive_material(stage, f"{root}_mat_{i}", glow_rgb(temp)[0] * gain))
            protos.append(p)
        self.inst.CreatePrototypesRel().SetTargets(protos)
        self._write(1 / 60)

    def update(self, dt: float, source=None, floor_point=None, jet=None):
        """source: 불티가 나오는 점. jet: 그라인더처럼 한쪽으로 뿜을 때의 속도 [m/s]."""
        g = np.array([0, 0, -9.81])
        self.v = self.v * np.exp(-2.5 * dt) + g * dt
        self.p = self.p + self.v * dt
        self.age = self.age + dt
        if floor_point is not None and len(self.p):
            d = (self.p - floor_point) @ self.n
            hit = (d < 0) & (self.v @ self.n < 0)
            self.p[hit] -= d[hit, None] * self.n
            self.v[hit] -= 1.35 * (self.v[hit] @ self.n)[:, None] * self.n     # 반발 0.35
            self.v[hit] *= 0.6
        keep = self.age < self.life
        self.p, self.v, self.life, self.age = self.p[keep], self.v[keep], self.life[keep], self.age[keep]
        if source is not None:
            # 단락 이행 때 몰려 나오므로 프레임마다 양이 크게 다르다
            k = min(self.rng.poisson(self.rate * dt * self.rng.gamma(0.6, 1 / 0.6)), self.cap - len(self.p))
            d = self.rng.normal(size=(k, 3)) + 1.1 * self.n
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            self.p = np.vstack([self.p, np.repeat(source[None], k, 0)])
            v = d * self.speed * self.rng.gamma(2.0, 0.6, (k, 1)) if jet is None else 0.7 * d + jet * self.rng.gamma(8.0, 1 / 8.0, (k, 1))
            self.v = np.vstack([self.v, v])
            self.life = np.concatenate([self.life, self.rng.gamma(2.0, 0.13, k)])
            self.age = np.concatenate([self.age, np.zeros(k)])
        self._write(dt)

    def _write(self, dt: float):
        from pxr import Vt
        k = len(self.p)
        sp = np.linalg.norm(self.v, axis=1)
        ux = self.v / np.maximum(sp, 1e-6)[:, None]
        # 길이: 노출 시간(한 프레임의 절반) 동안 움직인 거리 = 모션 블러
        scale = np.column_stack([np.maximum(sp * dt * 0.5, 4e-4), np.full(k, self.width), np.full(k, self.width)])
        quat = np.column_stack([np.zeros(k), -ux[:, 2], ux[:, 1], 1 + ux[:, 0]])       # x축 → 속도 방향 (xyzw)
        quat /= np.maximum(np.linalg.norm(quat, axis=1, keepdims=True), 1e-9)
        f = self.age / np.maximum(self.life, 1e-6)
        self.inst.CreateProtoIndicesAttr().Set(Vt.IntArray.FromNumpy(np.digitize(f, [0.35, 0.7]).astype(np.int32)))
        self.inst.CreatePositionsAttr().Set(Vt.Vec3fArray.FromNumpy(self.p.astype(np.float32)))
        self.inst.CreateScalesAttr().Set(Vt.Vec3fArray.FromNumpy(scale.astype(np.float32)))
        self.inst.CreateOrientationsAttr().Set(Vt.QuathArray.FromNumpy(quat.astype(np.float16)))


class WeldFX:
    def __init__(self, stage, wps, seam, root: str = "/World/weld", seed: int = 0,
                 arc_intensity: float = 1.5e7, bead_glow: float = 2.2):
        """seam: 용접선 (진행 방향과 면 법선을 읽는다)."""
        from pxr import Gf, UsdGeom, UsdLux, UsdShade
        self.stage, self.wps, self.seam, self.n, self.root = stage, wps, seam, seam.surface_normal, root
        self.rng = np.random.default_rng(seed)
        self.arc_intensity, self.bead_glow = arc_intensity, bead_glow
        UsdGeom.Xform.Define(stage, root)
        self.mat = _bead_material(stage, f"{root}/bead_mat")
        self.light = UsdLux.SphereLight.Define(stage, f"{root}/arc_light")
        self.light.CreateRadiusAttr(0.0015)
        self.light.CreateColorAttr(Gf.Vec3f(0.72, 0.84, 1.0))
        self.light.CreateIntensityAttr(0.0)
        self._light_op = UsdGeom.Xformable(self.light).AddTranslateOp()
        self.arc = UsdGeom.Sphere.Define(stage, f"{root}/arc")
        self.arc.CreateRadiusAttr(0.0013)
        UsdShade.MaterialBindingAPI.Apply(self.arc.GetPrim()).Bind(
            emissive_material(stage, f"{root}/arc_mat", (700, 820, 1000)))
        self._arc_op = UsdGeom.Xformable(self.arc).AddTranslateOp()
        self.laser = UsdGeom.BasisCurves.Define(stage, f"{root}/laser")
        self.laser.CreateTypeAttr("linear")
        self.laser.CreateWidthsAttr([0.0004])
        self.laser.SetWidthsInterpolation("constant")
        UsdShade.MaterialBindingAPI.Apply(self.laser.GetPrim()).Bind(
            emissive_material(stage, f"{root}/laser_mat", (16.0, 0.5, 0.3)))
        self.sparks = Sparks(stage, f"{root}/sparks", self.n, self.rng)
        g = groove_of(wps)
        self.top_mm = g.depth_mm if g else 0.0                          # 루트에서 판재 윗면까지
        self.beads: list[BeadMesh] = []
        self._pass, self._t, self._hist, self._s = -1, None, deque(), None
        self.melt_yield = 1.0                                           # BeadMesh 로 넘긴다
        self.lift = 0.0                                                 # 아크 빛을 법선 방향으로 올리는 거리 [m] (멀리서 찍는 컷)
        self._set_arc(None)

    def _ahead(self, s: float) -> float:
        """마지막 줄에서 앞으로 간 거리. 한 바퀴 도는 이음은 끝에서 0 으로 돌아간다."""
        d, L = s - self._s, self.seam.length
        return (d + L / 2) % L - L / 2 if np.linalg.norm(self.seam.points[0] - self.seam.points[-1]) < 1e-6 else d

    def _set_arc(self, point):
        from pxr import Gf
        on = point is not None
        self.arc.CreateVisibilityAttr("inherited" if on else "invisible")
        # 밝기 불규칙 점멸: 평균 1, 단락 순간에는 거의 꺼진다
        k = 0.0 if not on else (0.08 if self.rng.random() < 0.12 else float(self.rng.gamma(9.0, 1 / 9.0)))
        self.light.GetIntensityAttr().Set(self.arc_intensity * k)
        if on:
            p = point + self.n * (0.0025 + self.lift)
            self._light_op.Set(Gf.Vec3d(*p.tolist()))
            self._arc_op.Set(Gf.Vec3d(*(point + self.n * (0.0008 + self.lift)).tolist()))

    def show_laser(self, points):
        """레이저가 모재에 닿은 점들 (N,3). 센서가 실제로 잰 값이며 None·결측이면 숨긴다."""
        from pxr import Vt
        pts = np.zeros((0, 3)) if points is None else np.asarray(points)[np.isfinite(points).all(1)]
        if len(pts) > 4:                                                 # 튄 측정은 선에서 뺀다
            h = pts @ self.n
            near = np.median(np.stack([np.roll(h, k) for k in (-2, -1, 0, 1, 2)]), axis=0)
            pts = pts[np.abs(h - near) < 0.0015] + self.n * 0.0002
        self.laser.CreateVisibilityAttr().Set("inherited" if len(pts) > 1 else "invisible")
        if len(pts) < 2:
            return
        self.laser.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.asarray(pts, np.float32)))
        self.laser.CreateCurveVertexCountsAttr().Set([len(pts)])

    def update(self, t, q, base, arc, arc_pass, draw: bool = True):
        """실행기 on_frame 과 같은 인자 (arc_pass = GRIND 면 arc 는 버 끝). draw=False 면 비드 상태만 쌓는다 (컷 시작 전까지 빨리 감기)."""
        dt = 1 / 60 if self._t is None else max(t - self._t, 1e-4)
        if self.seam.normals is not None and arc is not None:              # 모서리를 돌면 빛·불꽃의 방향도 같이 돈다
            self.n = self.sparks.n = self.seam.normal(seam_frame(self.seam, np.asarray(arc))[0])
        if arc_pass != self._pass:
            if self._s is not None:                                        # 아크를 끈 자리까지 채우고 끝낸다 (중심선은 평균이라 아크보다 조금 뒤에 있다)
                b, (at, end) = self.beads[-1], self._hist[-1]
                s, _, tan, _ = seam_frame(self.seam, np.asarray(end))
                for d in np.arange(ROW_MM / 1000, self._ahead(s), ROW_MM / 1000):
                    b.add_row(b.c[-1] + ROW_MM / 1000 * tan, tan, at, self.seam.normal(s), s * 1000)
                b.done, b.drawn = True, -np.inf
            if arc_pass >= 0:
                self.beads.append(BeadMesh(self.stage, f"{self.root}/bead_{len(self.beads):03d}", self.wps, arc_pass,
                                           self.n, self.mat, self.bead_glow))
                self.beads[-1].melt_yield = self.melt_yield
            self._hist.clear()
            self._s = None
        self._pass, self._t = arc_pass, t
        if arc_pass >= 0:
            if not self._hist:
                self._start = np.array(arc)
            f = self.wps.weaving.frequency_hz if self.wps.weaving.pattern != "none" else 0.0
            self._hist.append((t, np.array(arc)))
            while f and t - self._hist[0][0] > 1 / f:
                self._hist.popleft()
            if not f:
                self._hist = deque([self._hist[-1]])
            c = np.mean([p for _, p in self._hist], axis=0)              # 위빙 한 주기 평균 = 비드 중심선
            # 진행 방향은 용접선에서 읽는다 (점 사이 방향은 잡음이 커서 비드 줄이 서로 꼬인다)
            s, _, tan, _ = seam_frame(self.seam, c)
            full = not f or t - self._hist[0][0] > 0.95 / f                # 첫 위빙 주기가 차기 전에는 중심이 치우친다
            if full and self._s is None:                                  # 아크를 켠 자리부터 지금까지를 채운다
                self._s = seam_frame(self.seam, self._start)[0]
                for d in np.arange(self._ahead(s), 0, -ROW_MM / 1000):
                    self.beads[-1].add_row(c - d * tan, tan, t, self.seam.normal(s), (s - d) * 1000)
                self._s = None
            if full and (self._s is None or self._ahead(s) >= ROW_MM / 1000):
                self.beads[-1].add_row(c, tan, t, self.seam.normal(s), s * 1000)
                self._s = s
        cut = False
        if arc_pass == GRIND:
            tan = seam_frame(self.seam, np.asarray(arc))[2]
            cut = any([b.grind(np.asarray(arc), tan) for b in self.beads])
        if not draw:
            self._set_arc(None)
            return
        for b in self.beads:
            if b.stale():
                b.refresh(t)
        self._set_arc(arc if arc_pass >= 0 else None)
        floor = None if arc is None else np.asarray(arc) + self.n * (self.top_mm - pass_levels(self.wps, max(arc_pass, 0), seam_frame(self.seam, np.asarray(arc))[0] * 1000)[0]) / 1000
        if arc_pass == GRIND and cut:
            _, p, tan, side = seam_frame(self.seam, np.asarray(arc))
            floor = p + self.n * self.top_mm / 1000
            self.sparks.update(dt, np.asarray(arc) + self.n * 0.003, floor, jet=side * 5.0 + self.n * 1.5)
        else:
            self.sparks.update(dt, np.asarray(arc) + self.n * 0.001 if arc_pass >= 0 else None, floor)

    def mark_defects(self, positions):
        """검사에서 불합격 사유가 된 결함 자리를 붉은 고리로. 빈 목록이면 지운다."""
        from pxr import UsdGeom, UsdShade, Vt
        ring = UsdGeom.BasisCurves.Define(self.stage, f"{self.root}/defect_marks")
        a = np.linspace(0, 2 * np.pi, 49)
        loops = []
        for p in positions:
            _, q, tan, side = seam_frame(self.seam, np.asarray(p))
            loops.append(q + self.n * (self.top_mm / 1000 + 0.0015) + 0.011 * (np.cos(a)[:, None] * tan + np.sin(a)[:, None] * side))
        ring.CreateTypeAttr("linear")
        ring.CreateWidthsAttr([0.0011])                                  # 처음부터 적어야 한다: 없으면 렌더러가 굵기 1 m 로 읽는다
        ring.SetWidthsInterpolation("constant")
        ring.CreateVisibilityAttr().Set("inherited" if loops else "invisible")      # 빈 곡선은 렌더러가 안 지운다
        if not loops:
            return
        ring.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.array(loops, np.float32).reshape(-1, 3)))
        ring.CreateCurveVertexCountsAttr().Set([len(a)] * len(loops))
        if not self.stage.GetPrimAtPath(f"{self.root}/mark_mat"):
            UsdShade.MaterialBindingAPI.Apply(ring.GetPrim()).Bind(emissive_material(self.stage, f"{self.root}/mark_mat", (9.0, 0.35, 0.2)))
