"""단지 전경: 진척에 따라 자라는 구조물, 로봇 무리, 아크 불빛, 하늘·해·안개. 물리 없음 (멀리서 보는 컷 전용).

구조물·로봇·아크의 위치와 시기는 현장 생성기의 일정 그대로다 (site/plant.py, site/crew.py).
아크의 깜빡임, 불빛 크기, 부재가 내려앉는 움직임은 보기용이다.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..site.builder import MATERIALS, Site
from ..site.crew import Robot
from ..site.sky import SKIES, files, mix
from ..site.usd import _quat, write
from .scene import RobotPuppet, _xform_from_matrix, bind, pbr_material
from .weld_fx import emissive_material

ROOT = Path(__file__).resolve().parents[2]
DROP_M, DROP_P = 6.0, 0.006                          # 부재가 이 높이에서, 진척 이만큼에 걸쳐 내려앉는다
HIDE_M = -800.0                                      # 아직 없는 부재는 땅속 깊이


def _f3(a):
    from pxr import Vt
    return Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(a, np.float32))


class GrowingSite:
    """progress 를 바꾸면 그 시점의 현장이 된다. 점 배열만 고쳐서 매 프레임 바꿀 수 있다."""

    def __init__(self, stage, site: Site, root: str = "/World/site"):
        from pxr import UsdGeom
        write(stage, site.at(np.inf), root)
        self._parts = []                             # (속성, 점 (N,3), 점마다의 t_on)
        for kind, rows in (("box", site._box), ("rod", site._rod)):
            mats = np.array([r[2] for r in rows])
            t = np.array([r[3] for r in rows])
            for m in sorted(set(mats)):
                at = UsdGeom.PointInstancer(stage.GetPrimAtPath(f"{root}/{kind}_{m}")).GetPositionsAttr()
                self._parts.append((at, np.array(at.Get()), t[mats == m]))
        for m in sorted({p["mat"] for p in site.panels}):
            at = UsdGeom.Mesh(stage.GetPrimAtPath(f"{root}/panel_{m}")).GetPointsAttr()
            t = np.array([p["t_on"] for p in site.panels if p["mat"] == m])
            P = np.array(at.Get())
            self._parts.append((at, P, np.repeat(t, len(P) // len(t))))
        self._last = None

    def set(self, progress: float, moving: bool = True):
        """moving=False: 내려앉는 중인 부재 없이 (시간이 멈춘 컷에서 철판이 공중에 떠 있지 않게)."""
        for at, P, t in self._parts:
            if self._last is not None and not np.any((t <= max(progress, self._last)) & (t > min(progress, self._last) - DROP_P)):
                continue
            u = np.clip((progress - t) / DROP_P, 0, 1) if moving else 1.0
            z = np.where(progress < t, HIDE_M, DROP_M * (1 - u) ** 2)
            at.Set(_f3(P + np.column_stack([np.zeros((len(z), 2)), z])))
        self._last = progress


class Crowd:
    """같은 종류의 로봇을 여러 대 (자세는 용접 자세 하나, 위치만 바뀐다)."""

    def __init__(self, stage, kind: str, n: int, arm_usd: str):
        from pxr import UsdGeom, Vt
        root = f"/World/crew/{kind}"
        self.inst = UsdGeom.PointInstancer.Define(stage, root)
        proto = UsdGeom.Xform.Define(stage, f"{root}/proto")
        self.model = _proto(stage, f"{root}/proto", kind, arm_usd)
        self.inst.CreatePrototypesRel().SetTargets([proto.GetPath()])
        self.inst.CreateProtoIndicesAttr(Vt.IntArray(n, 0))
        self.inst.CreatePositionsAttr(); self.inst.CreateOrientationsAttr()
        self.n = n

    def set(self, poses: list[np.ndarray | None]):
        from pxr import Vt
        T = np.repeat(np.eye(4)[None], self.n, 0)
        T[:, 2, 3] = HIDE_M
        for i, p in enumerate(poses):
            if p is not None:
                T[i] = p
        self.inst.GetPositionsAttr().Set(_f3(T[:, :3, 3]))
        self.inst.GetOrientationsAttr().Set(Vt.QuathArray.FromNumpy(_quat(T[:, :3, :3]).astype(np.float16)))


def _proto(stage, root: str, kind: str, arm_usd: str):
    """몸통 원점에 선 로봇 한 대 (팔은 용접 자세)."""
    from ..bases import MagneticSpider, Quadruped, VacuumSpider, dog_model
    from ..robot import load_chain
    q = weld_posture(kind)
    if kind == "quadruped":
        from .dog import DogPuppet
        feet = dog_model.LegOdometry(np.eye(4), dog_model.stand_joints()).feet
        legs = dog_model.leg_ik(feet + [0, 0, dog_model.STAND_HEIGHT - dog_model.WORK_HEIGHT], dog_model.stand_joints())
        DogPuppet(stage, f"{root}/dog").pose(legs, q, np.eye(4))
        return Quadruped()
    arm = RobotPuppet(stage, f"{root}/arm", arm_usd, load_chain())
    if kind == "amr":
        from run_offline import make_base
        from .amr import build_amr
        model = make_base("amr", None)
        build_amr(stage, np.eye(4), physics=False, root=f"{root}/amr")
    else:
        from ..surface import PlaneSurface
        from .spider import SpiderPuppet
        model = VacuumSpider() if kind == "vacuum" else MagneticSpider()
        n = np.array([0, 0, 1.0])
        feet, _ = model.legs.stand(np.eye(4), PlaneSurface(-n * model.body_offset_m, n))
        SpiderPuppet(stage, f"{root}/spider", model.legs, kind == "vacuum").pose(model.legs.ik(np.eye(4), feet, np.repeat(n[None], 4, 0)), np.eye(4))
    arm.pose(q, model.mount_offset)
    return model


def weld_posture(kind: str) -> np.ndarray:
    """용접선 가운데를 용접할 때의 팔 관절각 (오프라인 IK)."""
    from run_offline import make_base, make_seam
    from ..robot import Q_HOME, load_chain
    from ..seam import Seam, torch_trajectory
    from ..wps import load_wps
    surface = {"spider": "wall", "vacuum": "wall", "amr": "deck", "quadruped": "rack"}[kind]
    seam, rng = make_seam(surface), np.random.default_rng(0)
    seam = Seam(seam.sample(np.linspace(seam.length / 2 - 0.02, seam.length / 2 + 0.02, 5))[0], seam.surface_normal)
    base = make_base(kind, rng, surface)
    T = base.arm_base(base.approach_pose(seam))
    _, poses = torch_trajectory(seam, load_wps(ROOT / "config" / "wps" / "1G.json"), 0.5)
    chain, q = load_chain(), Q_HOME
    for _ in range(4):                                # 시작 자세에서 멀면 나눠 푼다
        q, ok, _ = chain.ik(np.linalg.inv(T) @ poses[len(poses) // 2], q)
    assert ok, f"{kind} 용접 자세를 풀지 못함"
    return q


class Arcs:
    """아크 불빛: 빛나는 공 + 가까운 것 몇 개는 진짜 조명."""

    def __init__(self, stage, n: int, size_m: float, gain: float = 40.0, lights: int = 0, lux: float = 4e5, root: str = "/World/arcs", seed: int = 0):
        from pxr import Gf, UsdGeom, UsdLux, UsdShade, Vt
        self.n, self.size, self.rng = n, size_m, np.random.default_rng(seed)
        self.inst = UsdGeom.PointInstancer.Define(stage, root)
        s = UsdGeom.Sphere.Define(stage, f"{root}/proto")
        s.CreateRadiusAttr(1.0)
        UsdShade.MaterialBindingAPI.Apply(s.GetPrim()).Bind(emissive_material(stage, f"{root}_mat", np.array([0.62, 0.80, 1.0]) * gain))
        self.inst.CreatePrototypesRel().SetTargets([s.GetPath()])
        self.inst.CreateProtoIndicesAttr(Vt.IntArray(n, 0))
        self.inst.CreatePositionsAttr(); self.inst.CreateScalesAttr()
        self.phase, self.rate = self.rng.uniform(0, 60, n), self.rng.uniform(0.6, 2.2, n)
        self.lux, self.lamps = lux, []
        for k in range(lights):
            L = UsdLux.SphereLight.Define(stage, f"{root}_light/l{k:03d}")
            L.CreateRadiusAttr(0.05); L.CreateColorAttr(Gf.Vec3f(0.62, 0.80, 1.0)); L.CreateIntensityAttr(0.0)
            self.lamps.append((L, UsdGeom.Xformable(L).AddTranslateOp()))

    def brightness(self, t: float) -> np.ndarray:
        """불빛마다 다른 깜빡임 (0~1): 몇 초 켜졌다 잠깐 꺼지고, 켜져 있을 때는 빠르게 떨린다."""
        return self.lit(t, np.arange(self.n)) * (0.55 + 0.45 * self.rng.random(self.n))

    def lit(self, t, i) -> np.ndarray:
        """시각 t 에 i 번째 불빛이 켜져 있나."""
        s = t * self.rate[i] + self.phase[i]
        return (np.sin(0.7 * s) + 0.6 * np.sin(1.9 * s + 1.3)) > -0.55

    def set(self, points: list[np.ndarray | None], t: float, eye=None):
        P = np.array([[0, 0, HIDE_M] if p is None else p for p in points], float)
        b = self.brightness(t)
        self.inst.GetPositionsAttr().Set(_f3(P))
        self.inst.GetScalesAttr().Set(_f3(np.repeat(np.maximum(self.size * b, 1e-4)[:, None], 3, 1)))
        if self.lamps:
            live = [i for i, p in enumerate(points) if p is not None]
            live = sorted(live, key=lambda i: np.linalg.norm(P[i] - eye))[:len(self.lamps)]
            from pxr import Gf
            for k, (L, op) in enumerate(self.lamps):
                L.GetIntensityAttr().Set(float(self.lux * b[live[k]]) if k < len(live) else 0.0)
                if k < len(live):
                    op.Set(Gf.Vec3d(*P[live[k]]))


class Crew:
    """편성표(site/crew.py)대로 움직이는 로봇 무리와 그 아크."""

    def __init__(self, stage, robots: list[Robot], arm_usd: str, arc_size_m: float = 0.25, lights: int = 0, models: bool = True, **kw):
        self.robots = robots
        kinds = sorted({r.kind for r in robots})
        self.crowds = {k: Crowd(stage, k, sum(r.kind == k for r in robots), arm_usd) for k in kinds} if models else {}
        self.arcs = Arcs(stage, len(robots), arc_size_m, lights=lights, **kw)

    def set(self, progress: float, t: float, eye=None) -> dict:
        st = [r.at(progress) for r in self.robots]
        for k, c in self.crowds.items():
            c.set([T for (T, _), r in zip(st, self.robots) if r.kind == k])
        out = max(0.03, self.arcs.size)                                   # 공의 반지름만큼 바깥으로: 철판을 뚫고 안쪽 벽에 비치지 않게
        self.arcs.set([None if s is None else s.real.points.mean(axis=0) + out * s.real.surface_normal for _, s in st], t, eye)
        return {"robots": sum(T is not None for T, _ in st), "arcs": sum(s is not None for _, s in st)}


class Sky:
    """하늘 그림 + 해. 여러 하늘을 섞을 수 있다 (낮밤이 바뀌는 컷)."""

    def __init__(self, stage):
        from pxr import UsdGeom, UsdLux
        self.dome = UsdLux.DomeLight.Define(stage, "/World/sky")           # 렌더러는 돔 조명을 하나만 쓴다
        self.dome.CreateTextureFileAttr(); self.dome.CreateTextureFormatAttr("latlong"); self.dome.CreateIntensityAttr(0.0)
        self._az = UsdGeom.Xformable(self.dome).AddRotateZOp()
        self.sun = UsdLux.DistantLight.Define(stage, "/World/sun")
        self.sun.CreateAngleAttr(0.6); self.sun.CreateIntensityAttr(0.0)
        self._sun = UsdGeom.Xformable(self.sun).AddTransformOp()

    def set(self, sky: dict[str, float], sun_deg=(0.0, 45.0), sun: float = 0.0, color=(1.0, 0.93, 0.84)):
        """sky: 하늘 이름(day·dusk·dawn·night) → 밝기. sun_deg: 해의 (방위, 고도) [도]."""
        from pxr import Gf
        path, k = mix(ROOT / "assets" / "site", sky)
        if self.dome.GetTextureFileAttr().Get() != path:
            self.dome.GetTextureFileAttr().Set(path)
        self.dome.GetIntensityAttr().Set(k)
        self.haze = sum(0.6 * k * np.array(SKIES[n][1]) for n, k in sky.items())          # 지평선 쪽 하늘의 밝기 = 안개 색
        self._az.Set(float(sun_deg[0]) + 180.0)                            # 그림 한가운데(해)는 -X 쪽에 놓인다
        a, e = np.radians(sun_deg)
        z = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])       # 빛은 -z 로 나간다
        x = np.cross([0, 0, 1.0], z) if abs(z[2]) < 0.999 else np.array([1.0, 0, 0])
        x /= np.linalg.norm(x)
        self._sun.Set(Gf.Matrix4d(*np.vstack([np.column_stack([np.column_stack([x, np.cross(z, x), z]), np.zeros(3)]), [0, 0, 0, 1]]).T.flatten().tolist()))
        self.sun.GetIntensityAttr().Set(float(sun) if e > 0 else 0.0)
        self.sun.CreateColorAttr().Set(Gf.Vec3f(*color))


def fog(radiance=(0.0, 0.0, 0.0), start_m: float = 200.0, density: float = 0.3):
    """실시간 렌더의 거리 안개. radiance 는 돔 조명과 같은 단위 (Sky.haze). density 0 이면 끈다."""
    import carb
    s = carb.settings.get_settings()
    s.set("/rtx/fog/enabled", density > 0)
    s.set("/rtx/fog/fogColor", tuple(0.0013 * float(c) for c in radiance))        # 낮·노을·밤에서 지평선 하늘과 밝기가 같아지게 잰 배율
    s.set("/rtx/fog/fogColorIntensity", 1.0)
    s.set("/rtx/fog/fogStartDist", float(start_m))
    s.set("/rtx/fog/fogDistanceDensity", float(density))
    s.set("/rtx/fog/fogHeightDensity", 0.0)


def _plane(stage, path: str, center, size_m: float, z: float, image: str | None, tile_m: float, color=(0.5, 0.5, 0.5), rough: str | None = None):
    """rough: 거칠기 그림 (없으면 0.95 한 값)."""
    from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt
    g = UsdGeom.Mesh.Define(stage, path)
    h = size_m / 2
    P = np.array([[-h, -h, 0], [h, -h, 0], [h, h, 0], [-h, h, 0]], float)
    uv = (P[:, :2] + h) / tile_m
    g.CreatePointsAttr(_f3(P + [*center, z]))
    g.CreateFaceVertexCountsAttr(Vt.IntArray([4])); g.CreateFaceVertexIndicesAttr(Vt.IntArray([0, 1, 2, 3]))
    g.CreateSubdivisionSchemeAttr("none")
    m = UsdShade.Material.Define(stage, f"{path}_mat")
    s = UsdShade.Shader.Define(stage, f"{path}_mat/pbr")
    s.CreateIdAttr("UsdPreviewSurface")
    s.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.95)
    c = s.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
    if image is None:
        c.Set(Gf.Vec3f(*map(float, color)))
    else:
        UsdGeom.PrimvarsAPI(g).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex").Set(Vt.Vec2fArray.FromNumpy(uv.astype(np.float32)))
        r = UsdShade.Shader.Define(stage, f"{path}_mat/st")
        r.CreateIdAttr("UsdPrimvarReader_float2"); r.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
        r.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        def texture(name, file, space):
            t = UsdShade.Shader.Define(stage, f"{path}_mat/{name}")
            t.CreateIdAttr("UsdUVTexture")
            t.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(file)
            for w in ("wrapS", "wrapT"):
                t.CreateInput(w, Sdf.ValueTypeNames.Token).Set("repeat")
            t.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(space)
            t.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(r.ConnectableAPI(), "result")
            return t
        t = texture("tex", image, "sRGB")
        t.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        c.ConnectToSource(t.ConnectableAPI(), "rgb")
        if rough:
            t = texture("rough", rough, "raw")
            t.CreateOutput("r", Sdf.ValueTypeNames.Float)
            s.GetInput("roughness").ConnectToSource(t.ConnectableAPI(), "r")
    m.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), "surface")
    bind(g.GetPrim(), m)


def ground(stage, near=None):
    """단지를 덮는 땅 한 장 + 지평선까지의 먼 땅. near: 카메라가 땅 가까이 가는 곳의 중심 (x, y) → 고운 흙 그림을 덧댄다."""
    from ..site.sky import LAND_RGB
    f = files(ROOT / "assets" / "site")
    _plane(stage, "/World/land_far", (850, 60), 80000.0, -0.6, None, 1.0, LAND_RGB)
    _plane(stage, "/World/land", (850, 60), 3600.0, 0.0, f["land"], 3600.0)
    if near is not None:
        _plane(stage, "/World/land_near", near, 400.0, 0.02, f["dirt"], 50.0)
