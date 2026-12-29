"""씬 구성: 바닥, 용접 판재(작업대·벽·천장), 로봇 USD 배치.

로봇 USD 준비:
  - OPTi3: 뉴로메카에서 받은 URDF(또는 CAD→URDF)를 Isaac Sim URDF Importer 로 USD 변환.
    python -m weldsim.isaac.import_urdf  → assets/opti3.usd
  - AMR: 뉴로메카 MOBY-RP (assets/moby). weldsim/isaac/amr.py 가 조립한다.
  - 로봇개: Isaac Lab 에셋의 사족보행 모델 + 몸통 위 장착판
  - 스파이더: 자체 모델. weldsim/isaac/spider.py 가 코드로 만든다.
"""

from __future__ import annotations

import os

import numpy as np


def _xform_from_matrix(prim, T: np.ndarray):
    from pxr import Gf, UsdGeom
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    m = Gf.Matrix4d(*T.T.flatten().tolist())        # USD 는 행벡터 규약 → 전치
    xf.AddTransformOp().Set(m)


def _quat_wxyz(R: np.ndarray) -> list[float]:
    from scipy.spatial.transform import Rotation
    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return [float(w), float(x), float(y), float(z)]


def add_lights(stage):
    """새 스테이지에는 조명이 없다 — 하늘빛 + 태양."""
    from pxr import Gf, UsdGeom, UsdLux
    UsdLux.DomeLight.Define(stage, "/World/sky").CreateIntensityAttr(600.0)
    sun = UsdLux.DistantLight.Define(stage, "/World/sun")
    sun.CreateIntensityAttr(1500.0)
    UsdGeom.XformCommonAPI(sun).SetRotate(Gf.Vec3f(-40, 25, 0))


def add_ground(stage, z: float = 0.0, size: float = 20.0):
    from pxr import UsdGeom, UsdPhysics, Gf
    g = UsdGeom.Cube.Define(stage, "/World/ground")
    g.CreateSizeAttr(1.0)
    UsdGeom.XformCommonAPI(g).SetScale(Gf.Vec3f(size, size, 0.02))
    UsdGeom.XformCommonAPI(g).SetTranslate(Gf.Vec3d(0, 0, z - 0.01))
    UsdPhysics.CollisionAPI.Apply(g.GetPrim())
    return g


def add_plate(stage, path: str, center, normal, size_xy=(1.4, 0.6), thickness: float = 0.012,
              color=(0.45, 0.45, 0.48)):
    """강판. normal 은 용접면 바깥쪽. 정적 충돌체로 만든다 (스파이더가 붙을 면)."""
    from pxr import UsdGeom, UsdPhysics, Gf, Vt
    n = np.asarray(normal, float); n /= np.linalg.norm(n)
    ref = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    x = ref - np.dot(ref, n) * n; x /= np.linalg.norm(x)
    y = np.cross(n, x)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([x, y, n])
    T[:3, 3] = np.asarray(center, float) - n * thickness / 2
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    cube.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(*color)]))
    S = np.diag([size_xy[0], size_xy[1], thickness, 1.0])
    _xform_from_matrix(cube.GetPrim(), T @ S)
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    return cube


def pbr_material(stage, path: str, color, metallic: float = 0.0, roughness: float = 0.6):
    from pxr import Gf, Sdf, UsdShade
    m = UsdShade.Material.Define(stage, path)
    s = UsdShade.Shader.Define(stage, path + "/pbr")
    s.CreateIdAttr("UsdPreviewSurface")
    s.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    s.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    s.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    m.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), "surface")
    return m


def bind(prim, material):
    from pxr import UsdShade
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)


def mottled(points, color, seed: int = 0, amount: float = 0.22) -> np.ndarray:
    """압연 강판의 얼룩: 여러 크기의 물결을 겹친 정점 색 (보기용)."""
    P, rng = np.asarray(points, float), np.random.default_rng(seed)
    v = np.zeros(len(P))
    for size, w in ((1.6, 1.0), (0.6, 0.8), (0.25, 0.6), (0.1, 0.4)):
        for _ in range(4):
            k = rng.normal(size=3)
            v += w * np.sin(P @ (k / np.linalg.norm(k)) * 2 * np.pi / (size * rng.uniform(0.7, 1.4)) + rng.uniform(0, 6.3)) / 4
    return np.asarray(color) * (1 + amount * v)[:, None]


def add_mesh(stage, path: str, points, quads, material=None, collide: bool = False, colors=None):
    """사각형 면 메시 (평평한 셰이딩). colors: 정점 색 (site.usd.material 의 tint 재질이 읽는다)."""
    from pxr import UsdGeom, UsdPhysics, Vt
    m = UsdGeom.Mesh.Define(stage, path)
    quads = np.asarray(quads, np.int32)
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(points, np.float32)))
    m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(quads), 4, np.int32)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(quads.reshape(-1)))
    m.CreateSubdivisionSchemeAttr("none")
    m.CreateDoubleSidedAttr(True)
    if colors is not None:
        m.CreateDisplayColorPrimvar("vertex").Set(Vt.Vec3fArray.FromNumpy(np.clip(colors, 0, 1).astype(np.float32)))
    if material is not None:
        bind(m.GetPrim(), material)
    if collide:
        UsdPhysics.CollisionAPI.Apply(m.GetPrim())
    return m


def solids(tri: np.ndarray) -> np.ndarray:
    """삼각형 (N,3,3) 마다 몇 번째 부품인지 (꼭짓점으로 이어진 것끼리 한 부품)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    _, f = np.unique(tri.reshape(-1, 3).round(5), axis=0, return_inverse=True)
    f = f.reshape(-1, 3)
    edges = np.vstack([f[:, :2], f[:, 1:]])
    return connected_components(coo_matrix((np.ones(len(edges)), edges.T), (f.max() + 1,) * 2), False)[1][f[:, 0]]


def add_triangles(stage, path: str, tri: np.ndarray, material, crease_deg: float = 32.0):
    """CAD 삼각형 (N,3,3). 둥근 면은 매끈하게, crease_deg 보다 꺾인 모서리는 각지게 보이도록 법선을 계산해 넣는다."""
    from pxr import UsdGeom, Vt
    from scipy.sparse import csr_matrix
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    tri, n = tri[np.linalg.norm(n, axis=1) > 1e-12], n[np.linalg.norm(n, axis=1) > 1e-12]
    unit, k = n / np.linalg.norm(n, axis=1, keepdims=True), 3 * len(tri)
    _, v = np.unique(tri.reshape(-1, 3).round(5), axis=0, return_inverse=True)
    at = csr_matrix((np.ones(k), (np.arange(k), v.reshape(-1))), (k, v.max() + 1))
    a, b = (at @ at.T).nonzero()                        # 같은 꼭짓점을 쓰는 모서리 쌍
    near = np.einsum("ij,ij->i", unit[a // 3], unit[b // 3]) > np.cos(np.radians(crease_deg))
    N = np.column_stack([np.bincount(a[near], n[b[near] // 3, c], k) for c in range(3)])
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(tri.reshape(-1, 3).astype(np.float32)))
    m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(tri), 3, np.int32)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.arange(k, dtype=np.int32)))
    m.CreateSubdivisionSchemeAttr("none"); m.CreateDoubleSidedAttr(True)
    m.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(N.astype(np.float32)))
    m.SetNormalsInterpolation("faceVarying")
    bind(m.GetPrim(), material)
    return m


def add_groove_plates(stage, path: str, seam, groove, half_width=0.3, run_out: float = 0.2,
                      surface=None, T: np.ndarray | None = None, look: str | None = None, gap_at=None):
    """맞댄 두 강판. 홈 바닥선 = seam.points, 윗면은 법선 방향으로 판두께만큼 위. 정적 충돌체.

    half_width: 홈에서 판 끝까지. 양쪽이 다르면 (왼쪽, 오른쪽). 면이 도는 이음(기둥)은 한 바퀴 이어진 강관 둘이 된다.
    surface: 곡면 강판이면 그 면 (홈 바닥 높이의 ShellSurface). T: 다 만든 뒤 통째로 옮기는 변환 (현장 오차).
    gap_at: 실제 루트 간격 (seam 의 위치 [m] → [mm]). 두 판이 그 절반씩 물러나고 바닥에 흰 세라믹 받침이 붙는다.
    look: site.builder.MATERIALS 이름 — 주면 그 재질에 얼룩을 넣는다 (곡면 강판 촬영용).
    """
    from pxr import UsdGeom
    UsdGeom.Xform.Define(stage, path)
    mill = pbr_material(stage, f"{path}/mill_scale", (0.16, 0.17, 0.19), 0.55, 0.55)
    if look:
        from ..site.builder import MATERIALS
        from ..site.usd import material as site_material
        mill = site_material(stage, f"{path}/{look}", look, tint=True)
    ground = pbr_material(stage, f"{path}/ground_steel", (0.50, 0.50, 0.50), 0.9, 0.33)
    d = groove.depth_mm / 1000
    b, fine = groove.width(groove.depth_mm) / 2000, 0.01 if gap_at else 0.03
    ring = seam.normals is not None
    if ring:
        if gap_at:
            raise ValueError("한 바퀴 이음의 벌어진 홈은 아직 그리지 못한다")
        pts, up, extra = seam.points, seam.normals, []
        tan = np.gradient(pts, axis=0)
        tan[[0, -1]] = pts[1] - pts[-2]                        # 한 바퀴 돌아 만나는 자리
        side = np.cross(up, tan / np.linalg.norm(tan, axis=1, keepdims=True))
    else:
        at = np.linspace(0, seam.length, 2 + (int(seam.length / fine) if surface or gap_at else 0))
        pts, tan = seam.sample(at)
        extra = np.linspace(run_out, 0, 2 + (int(run_out / 0.03) if surface else 0))[:-1]
        pts = np.vstack([pts[0] - extra[:, None] * tan[0], pts, pts[-1] + extra[::-1, None] * tan[-1]])
        tan = np.vstack([np.repeat(tan[:1], len(extra), 0), tan, np.repeat(tan[-1:], len(extra), 0)])
        up, side = seam.surface_normal, np.cross(seam.surface_normal, tan)
    e = np.zeros((len(pts), 1))                                  # 줄마다 루트 간격의 절반 [m]
    if gap_at:
        e[:, 0] = np.interp(np.arange(len(pts)), np.arange(len(at)) + len(extra), [float(gap_at(s)) / 2000 for s in at])

    def lay(p, y, h):
        if surface is None:
            return p + y * side + h * up
        hit = [surface.project(x) for x in p + y * side]
        return np.array([q + h * n for q, n in hit])

    for name, sg, half in zip(("left", "right"), (1.0, -1.0), np.broadcast_to(half_width, 2).tolist()):
        ys = np.linspace(half, b, 2 + (int(half / 0.03) if surface else 0))        # 곡면은 3 cm 마다 꺾는다
        prof = [(half, 0.0), (half, d), *((y + e, d) for y in ys[1:]), (e, 0.0)]
        P = np.stack([lay(pts, sg * y, h) for y, h in prof], axis=1)
        if T is not None:
            P = P @ T[:3, :3].T + T[:3, 3]
        n, m = len(pts), len(prof)
        idx = np.arange(n * m).reshape(n, m)
        strip = lambda a, c: np.column_stack([idx[:-1, a], idx[1:, a], idx[1:, c], idx[:-1, c]])  # noqa: E731
        ends = [[row[0], row[k], row[k + 1], row[m - 1]][::o] for row, o in ((idx[0], 1), (idx[-1], -1))
                for k in range(1, m - 2)] if surface else [idx[0], idx[-1, ::-1]]             # 한 바퀴 이어진 강관에는 끝면이 없다
        body = np.vstack([*(strip(k, k + 1) for k in range(m - 2)), strip(m - 1, 0), *([] if ring else [ends])])
        bevel = strip(m - 2, m - 1)
        if sg > 0:                      # 레이캐스트는 앞면만 맞는다 → 양쪽 판 모두 면이 바깥을 보게
            body, bevel = body[:, ::-1], bevel[:, ::-1]
        add_mesh(stage, f"{path}/{name}", P.reshape(-1, 3), body, mill, collide=True,
                 colors=mottled(P.reshape(-1, 3), MATERIALS[look][0], seed=int(sg > 0)) if look else None)
        add_mesh(stage, f"{path}/{name}_bevel", P.reshape(-1, 3), bevel, ground, collide=True)
    if gap_at:                                                  # 받침: 쇳물이 벌어진 바닥으로 흘러내리지 않게 뒤에 댄 세라믹 (가정)
        P = np.stack([lay(pts, y, h) for y, h in ((0.02, 0.0), (0.02, -0.006), (-0.02, -0.006), (-0.02, 0.0))], axis=1)
        P = P if T is None else P @ T[:3, :3].T + T[:3, 3]
        idx = np.arange(4 * len(pts)).reshape(-1, 4)
        quads = np.vstack([np.column_stack([idx[:-1, a], idx[1:, a], idx[1:, c], idx[:-1, c]]) for a, c in ((0, 1), (1, 2), (2, 3), (3, 0))])
        white = pbr_material(stage, f"{path}/ceramic", (0.82, 0.80, 0.74), 0.0, 0.85)
        add_mesh(stage, f"{path}/backing", P.reshape(-1, 3), quads, white, collide=True)


def add_laser_sensor(stage, arm_root: str, mount: np.ndarray):
    """토치에 브라켓으로 붙은 레이저 센서 (보기용, 충돌·질량 없음 — 공구 질량 3 kg 가정에 포함).

    mount: TCP → 레이저가 나오는 점 (x = 진행 방향, z = 모재 쪽)."""
    from pxr import Usd, UsdGeom
    tcp = next(p for p in Usd.PrimRange(stage.GetPrimAtPath(arm_root)) if p.GetName() == "torch_tcp")
    g = UsdGeom.Xform.Define(stage, tcp.GetPath().AppendChild("laser_sensor"))
    _xform_from_matrix(g.GetPrim(), mount)
    body = pbr_material(stage, f"{arm_root}/laser_body_mat", (0.06, 0.062, 0.068), 0.6, 0.38)
    trim = pbr_material(stage, f"{arm_root}/laser_trim_mat", (0.75, 0.28, 0.02), 0.2, 0.45)
    lens = pbr_material(stage, f"{arm_root}/laser_lens_mat", (0.10, 0.01, 0.01), 0.1, 0.08)
    out = float(np.hypot(*mount[:2, 3]))                       # 토치 축 ~ 센서 중심
    for name, size, at, look in (("case", (0.022, 0.046, 0.052), (0, 0, -0.030), body), ("band", (0.0226, 0.0466, 0.005), (0, 0, -0.046), trim),
                                 ("window", (0.010, 0.032, 0.002), (0, 0, -0.0032), lens),
                                 ("bracket", (out, 0.014, 0.008), (-out / 2, 0, -0.030), body), ("clamp", (0.034, 0.034, 0.014), (-out, 0, -0.030), body)):
        c = UsdGeom.Cube.Define(stage, g.GetPath().AppendChild(name))
        c.CreateSizeAttr(1.0)
        T = np.diag([*size, 1.0])
        T[:3, 3] = at
        _xform_from_matrix(c.GetPrim(), T)
        bind(c.GetPrim(), look)


def add_grinder(stage, arm_root: str, mount: np.ndarray):
    """레이저 반대편의 소형 회전 버 (보기용, 질량은 공구 3 kg 가정에 포함). mount: TCP → 내린 버 끝.

    반환: slide(out) — 0 이면 올리고 1 이면 내린다. 실행기의 grinder_out 을 그대로 넣는다."""
    from pxr import Usd, UsdGeom
    from ..executor import GRINDER_STROKE_M
    tcp = next(p for p in Usd.PrimRange(stage.GetPrimAtPath(arm_root)) if p.GetName() == "torch_tcp")
    g = UsdGeom.Xform.Define(stage, tcp.GetPath().AppendChild("grinder"))
    _xform_from_matrix(g.GetPrim(), mount)
    moving = UsdGeom.Xform.Define(stage, g.GetPath().AppendChild("slide"))
    op = UsdGeom.Xformable(moving).AddTranslateOp()
    looks = {"steel": ((0.55, 0.55, 0.56), 0.9, 0.3), "body": ((0.05, 0.05, 0.055), 0.4, 0.4), "grip": ((0.75, 0.28, 0.02), 0.2, 0.45)}
    looks = {k: pbr_material(stage, f"{arm_root}/grinder_{k}", *v) for k, v in looks.items()}
    for name, kind, r, h, z, look in (("burr", "Cone", 0.0032, 0.010, -0.005, "steel"), ("shank", "Cylinder", 0.0025, 0.030, -0.025, "steel"),
                                      ("collet", "Cylinder", 0.008, 0.016, -0.046, "steel"), ("motor", "Cylinder", 0.0165, 0.085, -0.096, "body"),
                                      ("ring", "Cylinder", 0.0172, 0.010, -0.066, "grip")):
        c = getattr(UsdGeom, kind).Define(stage, moving.GetPath().AppendChild(name))
        c.CreateRadiusAttr(r); c.CreateHeightAttr(h); c.CreateAxisAttr("Z")
        UsdGeom.XformCommonAPI(c).SetTranslate((0, 0, z))
        bind(c.GetPrim(), looks[look])
    out = float(np.hypot(*mount[:2, 3]))
    u = -mount[:2, 3] / out                                    # 그라인더 → 토치 방향 (버 좌표는 TCP 와 나란하다)
    T = np.eye(4)
    T[:2, :2] = [[u[0], -u[1]], [u[1], u[0]]]
    T[:3, 3] = u[0] * out / 2, u[1] * out / 2, -0.126         # 올리든 내리든 모터 몸통을 잡는 높이
    arm = UsdGeom.Cube.Define(stage, g.GetPath().AppendChild("bracket"))
    arm.CreateSizeAttr(1.0)
    _xform_from_matrix(arm.GetPrim(), T @ np.diag([out, 0.014, 0.010, 1.0]))
    bind(arm.GetPrim(), looks["body"])
    slide = lambda out: op.Set((0.0, 0.0, -GRINDER_STROKE_M * (1.0 - float(out))))      # noqa: E731
    slide(0.0)
    return slide


def aim_light(light, from_dir):
    """평행광·면광을 from_dir 쪽에서 원점 쪽으로 비추게 한다 (빛은 로컬 -z 로 나간다)."""
    z = np.asarray(from_dir, float) / np.linalg.norm(from_dir)
    x = np.cross([0, 0, 1.0] if abs(z[2]) < 0.95 else [0, 1.0, 0], z)
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([x, np.cross(z, x), z])
    _xform_from_matrix(light.GetPrim(), T)
    return T


class RobotPuppet:
    """물리 없이 관절값대로 놓는 로봇 (테이크 재생용)."""

    def __init__(self, stage, path: str, usd_path: str, chain):
        from pxr import Usd, UsdGeom
        self.chain = chain
        self.root = add_robot_usd(stage, path, usd_path)
        prims = {p.GetName(): p for p in Usd.PrimRange(self.root)}
        self._ops = {}
        for name, _ in chain.link_locals(np.zeros(chain.dof)):
            xf = UsdGeom.Xformable(prims[name])
            xf.ClearXformOpOrder()
            self._ops[name] = xf.AddTransformOp(opSuffix="puppet")
        self._root_op = UsdGeom.Xformable(self.root).AddTransformOp(opSuffix="puppet")

    def pose(self, q, base: np.ndarray):
        from pxr import Gf
        self._root_op.Set(Gf.Matrix4d(*np.asarray(base).T.flatten().tolist()))
        for name, T in self.chain.link_locals(q):
            self._ops[name].Set(Gf.Matrix4d(*T.T.flatten().tolist()))


def add_robot_usd(stage, prim_path: str, usd_path: str, pose: np.ndarray | None = None):
    """로봇 USD 를 레퍼런스로 붙인다. 상대경로는 이름 없는 스테이지에서 못 찾으므로 절대경로로."""
    from pxr import Usd, UsdGeom, UsdPhysics
    prim = UsdGeom.Xform.Define(stage, prim_path).GetPrim()
    prim.GetReferences().AddReference(usd_path if "://" in usd_path else os.path.abspath(usd_path))
    if pose is not None:
        _xform_from_matrix(prim, pose)
    # RigidPrim 은 이 API 가 없으면 재생 중에 붙이는데, 그러면 아티큘레이션이 깨진다(관절 0개). 미리 붙인다.
    for p in Usd.PrimRange(prim):
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            p.AddAppliedSchema("PhysxRigidBodyAPI")
    return prim


def find_arm_root_body(stage, arm_root: str) -> str:
    """팔의 루트 링크(아티큘레이션 루트 강체) 경로. 변환기마다 링크 계층이 달라서 찾아 쓴다."""
    from pxr import Usd, UsdPhysics
    for prim in Usd.PrimRange(stage.GetPrimAtPath(arm_root)):
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI) and prim.HasAPI(UsdPhysics.RigidBodyAPI):
            return str(prim.GetPath())
    raise RuntimeError(f"{arm_root} 아래에 아티큘레이션 루트 강체가 없음 — USD 변환 결과를 확인")


def fix_arm_to_world(stage, arm_root: str, arm_root_body: str, pose: np.ndarray):
    """고정 베이스: 월드 ↔ 루트 링크 고정 조인트. 루트 API 를 조인트로 옮겨야 PhysX 가 고정 베이스로 푼다."""
    from pxr import UsdPhysics
    j = mount_arm_on_base(stage, f"{arm_root}/fix_base_joint", None, arm_root_body, pose)
    stage.GetPrimAtPath(arm_root_body).RemoveAPI(UsdPhysics.ArticulationRootAPI)
    UsdPhysics.ArticulationRootAPI.Apply(j.GetPrim())


def mount_arm_on_base(stage, joint_path: str, base_body: str | None, arm_root_body: str,
                      mount_offset: np.ndarray):
    """팔 루트 링크를 이동 베이스 몸통에 고정 조인트로 붙인다 (베이스 → 팔 = mount_offset).

    base_body=None 이면 월드에 붙인다 (mount_offset = 월드 자세)."""
    from pxr import UsdPhysics, Gf
    j = UsdPhysics.FixedJoint.Define(stage, joint_path)
    if base_body is not None:
        j.CreateBody0Rel().SetTargets([base_body])
    j.CreateBody1Rel().SetTargets([arm_root_body])
    j.CreateLocalPos0Attr(Gf.Vec3f(*mount_offset[:3, 3].tolist()))
    j.CreateLocalRot0Attr(Gf.Quatf(*_quat_wxyz(mount_offset[:3, :3])))
    j.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
    j.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
    return j
