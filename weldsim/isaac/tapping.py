"""첫 출선 (연출). 유체 계산이 아니라 흐르는 것처럼 보이는 그림이다 → 화면에 "연출" 을 적고 시연영상에는 쓰지 않는다."""

from __future__ import annotations

import numpy as np

from ..heat import glow_rgb
from ..site.sky import fbm

JET_S, RUN_M_S = 0.5, 7.0              # 출선구에서 탕도까지 떨어지는 시간, 탕도에서 앞으로 가는 속도 (보기용)
WARM_S, WARM_M = 3.2, 0.42             # 열리기 전 출선구가 달아오르는 시간, 달아오르는 자리의 반지름 (보기용)


def _box(stage, path, center, size, mat):
    from pxr import Gf, UsdGeom
    from .scene import bind
    b = UsdGeom.Cube.Define(stage, path)
    b.CreateSizeAttr(1.0)
    b.AddTranslateOp().Set(Gf.Vec3d(*map(float, center))); b.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
    bind(b.GetPrim(), mat)


class _Glow:
    """발광색을 점마다 정하는 격자 면 (n 줄 × m 점)."""

    def __init__(self, stage, path, n, m, material):
        from pxr import Sdf, UsdGeom, UsdShade, Vt
        self.mesh = UsdGeom.Mesh.Define(stage, path)
        i = np.arange((n - 1) * m).reshape(n - 1, m)[:, :-1].ravel()
        self.mesh.CreateFaceVertexCountsAttr(Vt.IntArray(len(i), 4))
        self.mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.column_stack([i, i + m, i + m + 1, i + 1]).ravel().astype(np.int32)))
        self.mesh.CreateSubdivisionSchemeAttr("none"); self.mesh.CreateDoubleSidedAttr(True)
        self.heat = UsdGeom.PrimvarsAPI(self.mesh).CreatePrimvar("heat", Sdf.ValueTypeNames.Float3Array, "vertex")
        UsdShade.MaterialBindingAPI.Apply(self.mesh.GetPrim()).Bind(material)

    def set(self, P, temp, gain):
        from pxr import Vt
        self.mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(P.reshape(-1, 3).astype(np.float32)))
        self.heat.Set(Vt.Vec3fArray.FromNumpy((glow_rgb(temp.ravel()) * gain).astype(np.float32)))


class Tapping:
    """출선구(hole)에서 +X 로 나와 탕도를 따라 흐르는 쇳물, 불티, 붉은 빛."""

    def __init__(self, stage, hole, floor_z: float, length_m: float = 30.0, root: str = "/World/tap", gain: float = 5.0, lux: float = 1.6e5):
        from pxr import Gf, Sdf, UsdGeom, UsdLux
        from .scene import pbr_material as pbr
        from .weld_fx import Sparks, _bead_material
        self.hole, self.L, self.gain, self.lux = np.asarray(hole, float), length_m, gain, lux
        x0, y0, z0 = self.hole
        self.v0 = np.array([4.2, 0.0, 0.3])
        fall = z0 - floor_z - 0.12
        self.t_fall = (self.v0[2] + np.sqrt(self.v0[2] ** 2 + 2 * 9.81 * fall)) / 9.81
        self.land = self.hole + [self.v0[0] * self.t_fall, 0, -fall]
        sand, dark = pbr(stage, f"{root}/sand", (0.16, 0.12, 0.09), roughness=0.95), pbr(stage, f"{root}/dark", (0.03, 0.028, 0.026), roughness=0.9)
        conc = pbr(stage, f"{root}/conc", (0.20, 0.19, 0.18), roughness=0.85)
        _box(stage, f"{root}/floor", (x0 + 7.4, y0, floor_z - 0.51), (13.0, 22.0, 1.0), conc)         # 노체와 주상 사이 바닥
        n = int(length_m / 0.6)                                                                         # 탕도 둑: 조금씩 어긋난 모래 덩이
        rng = np.random.default_rng(2)
        for k in range(n):
            for sg in (-1, 1):
                w, h = 0.42 + 0.08 * rng.random(), 0.34 + 0.08 * rng.random()
                _box(stage, f"{root}/bank_{k}_{'ab'[sg > 0]}", (x0 + 1.0 + 0.6 * k, y0 + sg * (0.62 + w / 2), floor_z + h / 2), (0.63, w, h), sand)
        _box(stage, f"{root}/bed", (x0 + 0.8 + length_m / 2, y0, floor_z + 0.02), (length_m, 1.4, 0.05), dark)
        _box(stage, f"{root}/mouth", (x0 - 0.15, y0, z0), (0.9, 1.5, 1.5), dark)                       # 출선구 둘레 내화물
        mat = _bead_material(stage, f"{root}/iron")
        self.n, self.m = 260, 13
        self.pool = _Glow(stage, f"{root}/pool", self.n, self.m, mat)
        self.jet = _Glow(stage, f"{root}/jet", 24, 11, mat)
        self.warm = _Glow(stage, f"{root}/warm", 9, 25, mat)
        self.noise = fbm((64, 2048), np.random.default_rng(5), 5, (3, 60))
        self.sparks = Sparks(stage, f"{root}/sparks", (0, 0, 1), np.random.default_rng(1), rate_hz=2600.0, cap=4000, width_m=2.2e-3, speed=3.2)
        self.lamps = []
        for k in range(6):
            s = UsdLux.SphereLight.Define(stage, f"{root}/lamp_{k}")
            s.CreateRadiusAttr(0.18); s.CreateColorAttr(Gf.Vec3f(1.0, 0.40, 0.11)); s.CreateIntensityAttr(0.0)
            s.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)
            x = self.land[0] - 0.4 + k * 3.2
            UsdGeom.Xformable(s).AddTranslateOp().Set(Gf.Vec3d(x, y0, floor_z + 0.75))
            self.lamps.append((s, x))
        self.glow = UsdLux.SphereLight.Define(stage, f"{root}/glow")                                     # 달아오른 출선구가 둘레를 비추는 빛
        self.glow.CreateRadiusAttr(0.18); self.glow.CreateColorAttr(Gf.Vec3f(1.0, 0.30, 0.07)); self.glow.CreateIntensityAttr(0.0)
        self.glow.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)
        UsdGeom.Xformable(self.glow).AddTranslateOp().Set(Gf.Vec3d(x0 + 1.1, y0, z0))
        self._t = None

    def front(self, t: float) -> float:
        """탕도에서 쇳물 앞머리의 x 거리 (떨어진 자리 기준) [m]."""
        return float(np.clip((t - self.t_fall) * RUN_M_S * np.exp(-max(t, 0) * 0.12), 0.0, self.L - 4.0))

    def set(self, t: float):
        """t: 출선구가 열린 뒤 지난 시간 [s] (음수 = 아직 안 열림)."""
        f = self.front(t)
        x = np.linspace(0, max(f, 0.01), self.n)
        u = np.linspace(-1, 1, self.m)
        X, U = np.meshgrid(x - 0.5, u, indexing="ij")
        half = 0.58 * np.sqrt(np.clip((f - x) / 0.8, 0.0, 1.0))[:, None]                      # 앞머리는 둥글게 좁아진다
        s = ((X - RUN_M_S * 0.45 * t) * 34).astype(int) % self.noise.shape[1]                  # 무늬가 흐름을 따라 내려간다
        r = ((U * 0.5 + 0.5) * 40).astype(int) + 8
        n1 = self.noise[r, s]
        z = 0.10 + 0.018 * n1 + 0.10 * np.exp(-((X - 0.1) / 0.5) ** 2) * (1 + 0.3 * np.sin(31 * t))
        P = np.stack([self.land[0] + X, self.land[1] + U * half, self.land[2] + z - 0.10], axis=-1)
        if t <= 0 or f <= 0:
            P[...] = [self.land[0], self.land[1], -50.0]
        temp = 1780 - 330 * np.clip(0.9 * n1 + 1.5 * np.abs(U) ** 3 - 0.3, 0, 1.6) - 6.0 * X   # 식은 껍질이 가장자리와 얼룩에
        self.pool.set(P, temp, self.gain)
        tt = np.linspace(0, self.t_fall * float(np.clip(t / self.t_fall, 0.001, 1)), 24)
        c = self.hole + np.outer(tt, self.v0) - np.outer(tt ** 2, [0, 0, 4.905])
        a = np.linspace(2 * np.pi, 0, 11)                                                       # 면이 바깥을 보게 (안쪽 면은 빛나지 않는다)
        rad = 0.07 + 0.10 * tt[:, None] + 0.012 * np.sin(9 * a + 40 * t + 30 * tt[:, None])
        J = np.stack([np.broadcast_to(c[:, :1], rad.shape), c[:, 1:2] + rad * np.cos(a), c[:, 2:] + rad * np.sin(a)], axis=-1)
        if t <= 0:
            J[..., 2] = -50.0
        self.jet.set(J, 1800.0 + 25 * np.sin(5 * a + 60 * tt[:, None] - 37 * t), 1.3 * self.gain)
        flick = 1 + 0.10 * np.sin(23 * t) + 0.07 * np.sin(41 * t + 1)
        for k, (lamp, x) in enumerate(self.lamps):
            on = np.clip((f - (x - self.land[0])) / 1.5, 0, 1) if t > 0 else 0.0
            lamp.GetIntensityAttr().Set(float(self.lux * on * flick * (1.6 if k == 0 else 1.0)))
        w = float(np.clip(1 + t / WARM_S, 0, 1))
        r, a = np.linspace(0.01, WARM_M, 9)[:, None], np.linspace(0, 2 * np.pi, 25)
        rag = 1 + 0.16 * np.sin(3 * a + 1.0) + 0.10 * np.sin(5 * a + 2.5) + 0.07 * np.sin(8 * a)        # 가장자리가 고르지 않게
        P = np.stack([np.full((9, 25), 0.32), r * rag * np.cos(a), r * rag * np.sin(a)], axis=-1) + self.hole
        self.warm.set(P, 700 + 950 * w * (1 - (r / WARM_M) ** 1.3) * np.ones(25) * (1 + 0.03 * np.sin(17 * t)), self.gain * (0.10 + 0.75 * w ** 3))
        self.glow.GetIntensityAttr().Set(float(2.2 * self.lux * w ** 2 * flick * np.clip(1 - t / 1.2, 0, 1)))
        dt = 1 / 30 if self._t is None else min(abs(t - self._t), 1 / 15)
        self._t = t
        self.sparks.update(dt, self.land + [0, 0, 0.1] if t > self.t_fall else None, self.land - [0, 0, 0.1])


def heat_haze(img: np.ndarray, box, t: float, px: float = 1.1) -> np.ndarray:
    """화면의 네모(box: x0, y0, x1, y1) 위쪽 공기가 일렁이게 그림을 조금 비튼다."""
    from scipy.ndimage import map_coordinates
    H, W = img.shape[:2]
    x0, y0, x1, y1 = [int(np.clip(v, 0, m)) for v, m in zip(box, (W, H, W, H))]
    if x1 - x0 < 8 or y1 - y0 < 8:
        return img
    y, x = np.mgrid[y0:y1, x0:x1].astype(float)
    edge = np.minimum.reduce([(x - x0) / 60, (x1 - x) / 60, (y - y0) / 120, (y1 - y) / 40]).clip(0, 1) * px
    dx = edge * (np.sin(y / 17 + 11 * t + 1.3 * np.sin(x / 41)) + 0.5 * np.sin(y / 8 + 17 * t + x / 29))
    dy = 0.5 * edge * np.sin(x / 13 + y / 11 + 9 * t)
    out = img.copy()
    for c in range(3):
        out[y0:y1, x0:x1, c] = map_coordinates(img[..., c].astype(float), [y + dy, x + dx], order=1, mode="nearest").clip(0, 255)
    return out
