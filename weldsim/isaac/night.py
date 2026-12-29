"""밤 장면의 빛과 공기: 쏟아지는 불티, 투광등, 작업등, 젖은 바닥, 빛줄기가 보이는 안개. 보기용이며 물리·품질 판정과 무관하다.

불티가 나오는 자리는 편성표(site/crew.py)의 아크 위치 그대로다.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..heat import glow_rgb
from .plant_view import ROOT, Arcs, _f3, _plane
from .weld_fx import emissive_material


class Shower:
    """아크마다 흘러내리는 불티. 시각 t 만으로 위치가 정해진다 (정지 그림과 영상이 같다)."""
    DRAG, SHUTTER = 0.8, 1 / 20                                     # 공기저항 [1/s], 노출 시간 [s] (줄무늬 길이)

    def __init__(self, stage, arcs: Arcs, per_arc: int = 120, width_m: float = 0.014, gain: float = 24.0, floor_z: float = 2.0,
                 rings=(), root: str = "/World/shower", seed: int = 0):
        """rings: [(z, 중심 xy, 바깥 반지름)] 불티가 걸리는 원형 발판."""
        from pxr import UsdGeom, UsdShade
        rng = np.random.default_rng(seed)
        self.arcs, self.k, self.width, self.floor, self.rings = arcs, per_arc, width_m, floor_z, rings
        n = arcs.n * per_arc
        self.life = rng.gamma(3.0, 0.95, n) + 0.3
        self.phase = rng.uniform(0, 60, n)
        self.dir, self.speed = rng.normal(size=(4096, 3)), rng.gamma(2.6, 1.5, 4096)
        self.inst = UsdGeom.PointInstancer.Define(stage, root)
        protos = []
        for i, (temp, g) in enumerate([(1850, 1.6), (1700, 1.0), (1450, 0.7), (1200, 0.5)]):
            c = UsdGeom.Cylinder.Define(stage, f"{root}/p{i}")
            c.CreateAxisAttr("X"); c.CreateHeightAttr(1.0); c.CreateRadiusAttr(0.5)
            UsdShade.MaterialBindingAPI.Apply(c.GetPrim()).Bind(emissive_material(stage, f"{root}_mat{i}", glow_rgb(temp)[0] * g * gain))
            protos.append(c.GetPath())
        self.inst.CreatePrototypesRel().SetTargets(protos)

    def set(self, points, normals, t: float):
        from pxr import Vt
        live = np.array([i for i, p in enumerate(points) if p is not None])
        j = (live[:, None] * self.k + np.arange(self.k)).ravel()
        src = np.repeat(live, self.k)
        turn, age = np.divmod(t + self.phase[j], self.life[j])
        h = (j * 7919 + turn.astype(int) * 104729) % 4096
        n = np.repeat(np.array([normals[i] for i in live]), self.k, 0)
        d = self.dir[h] + 1.7 * n + [0, 0, 0.4]
        v0 = d / np.linalg.norm(d, axis=1, keepdims=True) * self.speed[h][:, None]
        vt = np.array([0, 0, -9.81]) / self.DRAG
        e = np.exp(-self.DRAG * age)[:, None]
        p0 = np.repeat(np.array([points[i] for i in live]), self.k, 0)
        p = p0 + vt * age[:, None] + (v0 - vt) * (1 - e) / self.DRAG
        v = vt + (v0 - vt) * e
        ok = self.arcs.lit(t - age, src) & (p[:, 2] > self.floor)         # 태어날 때 아크가 켜져 있던 것만
        for z, c, r in self.rings:                                       # 발판에 걸린 불티
            ok &= ~((p[:, 2] < z) & (p0[:, 2] > z) & (np.hypot(*(p[:, :2] - c).T) < r) & (h % 5 < 2))      # 격자 발판: 다섯에 셋은 빠져나간다
        p, v, f = p[ok], v[ok], (age / self.life[j])[ok]
        sp = np.linalg.norm(v, axis=1); u = v / sp[:, None]
        q = np.column_stack([np.zeros(len(u)), -u[:, 2], u[:, 1], 1 + u[:, 0]])
        q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-9)
        w = self.width * (1.15 - 0.7 * f)
        self.inst.CreateProtoIndicesAttr().Set(Vt.IntArray.FromNumpy(np.digitize(f, [0.2, 0.5, 0.8]).astype(np.int32)))
        self.inst.CreatePositionsAttr().Set(_f3(p))
        self.inst.CreateScalesAttr().Set(_f3(np.column_stack([np.maximum(sp * self.SHUTTER, 0.03), w, w])))
        self.inst.CreateOrientationsAttr().Set(Vt.QuathArray.FromNumpy(q.astype(np.float16)))


def glow_balls(stage, root: str, points, radius: float, rgb):
    """빛나는 공 여러 개 (작업등·장애등·먼 불빛). 조명은 아니다."""
    from pxr import UsdGeom, UsdShade, Vt
    P = np.asarray(points, float)
    inst = UsdGeom.PointInstancer.Define(stage, root)
    s = UsdGeom.Sphere.Define(stage, f"{root}/proto")
    s.CreateRadiusAttr(float(radius))
    UsdShade.MaterialBindingAPI.Apply(s.GetPrim()).Bind(emissive_material(stage, f"{root}_mat", rgb))
    inst.CreatePrototypesRel().SetTargets([s.GetPath()])
    inst.CreateProtoIndicesAttr(Vt.IntArray(len(P), 0)); inst.CreatePositionsAttr(_f3(P))


def lamp(stage, path: str, at, rgb, intensity: float, radius: float, aim=None, cone_deg: float = 180.0, soft: float = 0.3):
    from pxr import Gf, UsdGeom, UsdLux
    L = UsdLux.SphereLight.Define(stage, path)
    L.CreateRadiusAttr(radius); L.CreateColorAttr(Gf.Vec3f(*rgb)); L.CreateIntensityAttr(float(intensity))
    if aim is None:
        UsdGeom.Xformable(L).AddTranslateOp().Set(Gf.Vec3d(*map(float, at)))
        return L
    UsdGeom.Xformable(L).AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float, at)), Gf.Vec3d(*map(float, aim)), Gf.Vec3d(0, 0, 1)).GetInverse())
    sh = UsdLux.ShapingAPI.Apply(L.GetPrim())
    sh.CreateShapingConeAngleAttr(cone_deg); sh.CreateShapingConeSoftnessAttr(soft)
    return L


WHITE, WARM = (0.86, 0.94, 1.0), (1.0, 0.66, 0.34)


def floods(stage, items, intensity: float = 1.1e7):
    """투광등: 조명 + 빛나는 등 넷."""
    heads = {False: [], True: []}
    for k, f in enumerate(items):
        d = (f.aim - f.at) / np.linalg.norm(f.aim - f.at)
        lamp(stage, f"/World/flood/l{k}", f.at, WARM if f.warm else WHITE, intensity * f.power, 0.25, f.aim, f.cone)
        side = np.cross(d, [0, 0, 1.0]); side /= np.linalg.norm(side)
        heads[f.warm] += [f.at - 0.12 * d + x * side for x in (-0.85, -0.28, 0.28, 0.85)]
    for warm, P in heads.items():
        if P:
            glow_balls(stage, f"/World/flood/heads_{int(warm)}", P, 0.15, np.array(WARM if warm else WHITE) * 60)


def posts(site, progress: float, step: int = 2) -> np.ndarray:
    """난간 기둥 꼭대기 (작업등 자리): step 개마다 하나."""
    P = [T[:3, 3] + [0, 0, size[1] / 2] for T, size, mat, t in site._rod
         if mat == "yellow" and size[1] < 1.2 and abs(T[2, 2]) > 0.99 and t <= progress]
    return np.array(P)[::step]


def far_lights(site, progress: float, n: int, seed: int = 0, keep=lambda p: True) -> np.ndarray:
    """먼 구조물에 켜진 작업등: 서 있는 철골 위에서 고른다."""
    P = np.array([T[:3, 3] + [0, 0, 0.4] for T, _, mat, t in site._box if mat in ("primer", "roof") and t <= progress and T[2, 3] > 3 and keep(T[:3, 3])])
    return P[np.random.default_rng(seed).choice(len(P), min(n, len(P)), replace=False)]


def wet_yard(stage, center, size_m: float = 160.0, tile_m: float = 40.0):
    """물 고인 콘크리트 마당: 젖은 자리는 어둡고 거울처럼 비친다."""
    from PIL import Image
    from ..site.sky import fbm
    folder = ROOT / "assets" / "site"
    if not (folder / "yard_rough.png").exists():
        rng = np.random.default_rng(11); w = 2048
        big, mid, fine = (fbm((w, w), rng, o, (b, b)) for o, b in ((5, 5), (4, 40), (2, 500)))
        wet = np.clip((big + 0.25 * mid + 0.15) * 2.6, 0, 1)
        dry = np.clip(0.105 * (1 + 0.16 * big + 0.16 * mid + 0.12 * fine), 0.02, 1)
        c = dry * (1 - 0.72 * wet)
        rgb = c[..., None] * np.array([1.0, 0.97, 0.92])
        Image.fromarray((np.clip(rgb, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)).save(folder / "yard.png")
        rough = np.clip(0.42 + 0.05 * mid + 0.04 * fine, 0.2, 0.7) * (1 - wet) + 0.03 * wet
        Image.fromarray((rough * 255).astype(np.uint8)).save(folder / "yard_rough.png")
    _plane(stage, "/World/yard", center, size_m, 0.03, str(folder / "yard.png"), tile_m, rough=str(folder / "yard_rough.png"))


def haze(density_m: float = 140.0, color=(0.62, 0.84, 1.0), height: float = 120.0, albedo: float = 0.95, aniso: float = 0.7):
    """빛줄기가 보이는 안개 (두 렌더 방식 모두). density_m: 빛이 1/e 로 줄어드는 거리에 해당하는 값 [m]."""
    import carb
    s = carb.settings.get_settings()
    r = "/rtx/raytracing/inscattering/"
    s.set("/rtx/fog/enabled", False)
    s.set("/rtx/raytracing/globalVolumetricEffects/enabled", True)
    for k, v in (("transmittanceMeasurementDistance", float(density_m)), ("transmittanceColor", (0.37, 0.37, 0.37)),
                 ("singleScatteringAlbedo", tuple(albedo * c for c in color)), ("anisotropyFactor", aniso), ("maxDistance", 600.0),
                 ("atmosphereHeight", float(height)), ("densityMult", 1.0), ("depthSlices", 255), ("pixelRatio", 4)):
        s.set(r + k, v)
