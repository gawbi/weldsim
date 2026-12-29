"""자석발 스파이더: USD 모델, 흡착력, 물리에서 걷기.

치수·역기구학·게이트는 bases/spider_legs.py 와 같은 것을 쓴다. 여기서는 그 관절 목표를 물리에 보낸다.
  흡착 = 발 강체에 면 쪽으로 미는 힘. 자석은 F0/(1 + 틈/g0)^2, 진공 패드는 둘레가 모두 닿아야 F0 이고 한 곳이라도 뜨면 0.
  붙잡아 두는 조인트가 없으므로
  떨어짐·미끄러짐은 PhysX 의 접촉과 마찰(μ 0.4)에서 저절로 나온다.
"""

from __future__ import annotations

import numpy as np

from ..bases.spider_legs import CrawlGait, SpiderLegs
from . import app as simapp
from .arm_driver import IsaacBaseAdapter, _np, _pose_from_pq
from .scene import _quat_wxyz, _xform_from_matrix, bind, pbr_material

LINKS = ("coxa", "femur", "tibia", "ankle_a", "ankle_b", "foot")
JOINTS = ("yaw", "hip", "knee", "ankle_pitch", "ankle_roll", "ankle_yaw")
LEG_MASS = (0.8, 1.2, 0.6, 0.05, 0.05, 0.5)          # 링크 질량 [kg] (가정값)
# 관절 제어 (가정값): 강성 [Nm/rad], 감쇠 [Nm·s/rad], 최대 토크 [Nm]
DRIVE = {"yaw": (5e4, 8e2, 250.0), "hip": (5e4, 8e2, 250.0), "knee": (5e4, 8e2, 250.0),
         "ankle_pitch": (60.0, 2.0, 15.0), "ankle_roll": (60.0, 2.0, 15.0), "ankle_yaw": (15.0, 1.0, 5.0)}
TOUCH = 0.0015                                        # 이보다 가까우면 닿은 것으로 본다 [m]


# --------------------------------------------------------------------------- 모양
def _hull(stage, path, points, material):
    """점들의 볼록 껍질 메시 (각진 부품)."""
    from pxr import UsdGeom, Vt
    from scipy.spatial import ConvexHull
    P = np.asarray(points, float)
    h = ConvexHull(P)
    F = h.simplices.copy()
    flip = np.einsum("ij,ij->i", np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]), h.equations[:, :3]) < 0
    F[flip] = F[flip][:, ::-1]
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(P.astype(np.float32)))
    m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(F), 3, np.int32)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(F.astype(np.int32).reshape(-1)))
    m.CreateSubdivisionSchemeAttr("none")
    bind(m.GetPrim(), material)
    return m


def _slab(x0, x1, w0, w1, h0, h1, c=0.25, z=0.0):
    """x0→x1 로 가며 폭·높이가 w0,h0 → w1,h1 로 바뀌는 막대 (모서리를 c 비율로 깎음)."""
    out = []
    for x, w, h in ((x0, w0, h0), (x1, w1, h1)):
        for sy in (-1, 1):
            for sz in (-1, 1):
                out += [(x, sy * w / 2, z + sz * h / 2 * (1 - c)), (x, sy * w / 2 * (1 - c), z + sz * h / 2)]
    return out


def _cyl(stage, path, r, h, axis, at, material):
    from pxr import Gf, Sdf, UsdGeom
    c = UsdGeom.Cylinder.Define(stage, path)
    c.CreateRadiusAttr(r); c.CreateHeightAttr(h); c.CreateAxisAttr(axis)
    UsdGeom.XformCommonAPI(c).SetTranslate(Gf.Vec3d(*map(float, at)))
    c.GetPrim().CreateAttribute("refinementEnableOverride", Sdf.ValueTypeNames.Bool).Set(True)      # 둥글게 (기본은 각진 10면)
    c.GetPrim().CreateAttribute("refinementLevel", Sdf.ValueTypeNames.Int).Set(2)
    bind(c.GetPrim(), material)
    return c


def _shapes(stage, root: str, legs: SpiderLegs, vacuum: bool = False):
    """보이는 모양만. 링크 프림 아래에 붙인다."""
    M = {k: pbr_material(stage, f"{root}/looks/{k}", *v) for k, v in {
        "shell": ((0.62, 0.63, 0.64), 0.1, 0.35), "dark": ((0.035, 0.037, 0.04), 0.3, 0.45),
        "motor": ((0.10, 0.10, 0.11), 0.7, 0.35), "accent": ((0.85, 0.22, 0.02), 0.1, 0.4),
        "magnet": ((0.33, 0.34, 0.36), 0.9, 0.3), "rubber": ((0.02, 0.02, 0.021), 0.0, 0.8)}.items()}
    t = f"{root}/trunk"
    hx, hy = legs.hip
    _hull(stage, f"{t}/deck", [(sx * x, sy * y, z) for sx in (-1, 1) for sy in (-1, 1)
                               for x, y, z in ((hx + 0.03, hy - 0.07, 0.0), (hx - 0.05, hy + 0.01, 0.0),
                                               (hx + 0.01, hy - 0.08, 0.055), (hx - 0.07, hy - 0.01, 0.055))], M["shell"])
    _hull(stage, f"{t}/belly", [(sx * x, sy * y, z) for sx in (-1, 1) for sy in (-1, 1)
                                for x, y, z in ((hx + 0.02, hy - 0.07, 0.0), (hx - 0.05, hy, 0.0), (hx - 0.05, hy - 0.08, -0.06))], M["dark"])
    _cyl(stage, f"{t}/mount", 0.085, 0.012, "Z", (0, 0, 0.055), M["motor"])
    for sy in (-1, 1):
        _hull(stage, f"{t}/stripe{'lr'[sy > 0]}", [(x, sy * (hy - 0.040) + y, 0.030 + z) for x in (-0.09, 0.09) for y in (-0.030, 0.034) for z in (0, 0.010)], M["accent"])
    for i in range(4):
        leg = f"{root}/leg{i}"
        _cyl(stage, f"{leg}_coxa/motor", 0.045, 0.085, "Z", (0, 0, 0), M["motor"])
        _cyl(stage, f"{leg}_coxa/cap", 0.036, 0.095, "Z", (0, 0, 0), M["dark"])
        _cyl(stage, f"{leg}_coxa/hip", 0.040, 0.100, "Y", (legs.coxa, 0, 0), M["motor"])
        _hull(stage, f"{leg}_femur/arm", _slab(0.0, legs.femur, 0.060, 0.046, 0.075, 0.056), M["shell"])
        _hull(stage, f"{leg}_femur/line", _slab(0.05, legs.femur - 0.05, 0.063, 0.052, 0.014, 0.012), M["accent"])
        _cyl(stage, f"{leg}_femur/knee", 0.033, 0.074, "Y", (legs.femur, 0, 0), M["motor"])
        _hull(stage, f"{leg}_tibia/shin", _slab(0.0, legs.tibia - 0.012, 0.048, 0.028, 0.056, 0.030), M["dark"])
        _cyl(stage, f"{leg}_ankle_a/ball", 0.019, 0.044, "Y", (0, 0, 0), M["motor"])
        z = -legs.ankle
        _cyl(stage, f"{leg}_foot/neck", 0.016, 0.030, "Z", (0, 0, z + 0.034), M["motor"])
        if vacuum:                                    # 고무 입술, 알루미늄 판, 정강이를 따라 올라가는 호스
            _cyl(stage, f"{leg}_foot/lip", legs.pad_radius, 0.012, "Z", (0, 0, z + 0.006), M["rubber"])
            _cyl(stage, f"{leg}_foot/plate", legs.pad_radius * 0.80, 0.010, "Z", (0, 0, z + 0.016), M["shell"])
            _cyl(stage, f"{leg}_tibia/hose", 0.007, legs.tibia * 0.8, "X", (legs.tibia * 0.45, 0, 0.034), M["accent"])
            continue
        _cyl(stage, f"{leg}_foot/housing", legs.pad_radius, 0.016, "Z", (0, 0, z + 0.015), M["dark"])
        _cyl(stage, f"{leg}_foot/magnet", legs.pad_radius * 0.93, 0.0075, "Z", (0, 0, z + 0.00375), M["magnet"])
    if vacuum:                                        # 몸통 뒤의 진공 탱크
        _cyl(stage, f"{t}/vacuum_tank", 0.042, 0.22, "Y", (-hx + 0.02, 0, 0.095), M["shell"])
        for sy in (-1, 1):
            _cyl(stage, f"{t}/band{'lr'[sy > 0]}", 0.044, 0.014, "Y", (-hx + 0.02, sy * 0.07, 0.095), M["accent"])


# --------------------------------------------------------------------------- 물리 모델
def build_spider(stage, root: str, legs: SpiderLegs, body: np.ndarray, q: np.ndarray, mass_kg: float = 30.0,
                 friction: float = 0.4, magnet_n: float = 800.0, physics: bool = True, vacuum: bool = False):
    """몸통 자세 body, 관절각 q(4×6) 로 선 스파이더. 링크 좌표는 SpiderLegs.frames 와 같다 (발 링크 원점 = 발목)."""
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade
    UsdGeom.Xform.Define(stage, root)
    pose = {"trunk": body}
    fr = legs.frames(body, q)
    for i in range(4):
        pose |= {f"leg{i}_{n}": fr[i, k] for k, n in enumerate(LINKS)}
    for name, T in pose.items():
        _xform_from_matrix(UsdGeom.Xform.Define(stage, f"{root}/{name}").GetPrim(), T)
    _shapes(stage, root, legs, vacuum)
    if not physics:
        return

    def rigid(name, mass, box, com=(0, 0, 0)):
        prim = stage.GetPrimAtPath(f"{root}/{name}")
        UsdPhysics.RigidBodyAPI.Apply(prim)
        m = UsdPhysics.MassAPI.Apply(prim)
        m.CreateMassAttr(float(mass))
        m.CreateCenterOfMassAttr(Gf.Vec3f(*map(float, com)))
        b = np.square(box)
        m.CreateDiagonalInertiaAttr(Gf.Vec3f(*(float(mass / 12 * (b.sum() - x)) for x in b)))      # 상자로 본 관성
        m.CreatePrincipalAxesAttr(Gf.Quatf(1, 0, 0, 0))
        return prim

    rigid("trunk", mass_kg - 4 * sum(LEG_MASS), (0.40, 0.40, 0.11))
    top = stage.GetPrimAtPath(root)                   # 팔도 이 아래에 붙여야 관절 목록이 한 번에 잡힌다
    UsdPhysics.ArticulationRootAPI.Apply(top)
    px = PhysxSchema.PhysxArticulationAPI.Apply(top)
    px.CreateEnabledSelfCollisionsAttr(False)
    px.CreateSolverPositionIterationCountAttr(32)
    px.CreateSolverVelocityIterationCountAttr(2)

    rubber = UsdShade.Material.Define(stage, f"{root}/looks/sole_friction")
    pm = UsdPhysics.MaterialAPI.Apply(rubber.GetPrim())
    pm.CreateStaticFrictionAttr(friction); pm.CreateDynamicFrictionAttr(friction); pm.CreateRestitutionAttr(0.0)
    PhysxSchema.PhysxMaterialAPI.Apply(rubber.GetPrim()).CreateFrictionCombineModeAttr("min")

    size = ((0.09, 0.09, 0.09), (legs.femur, 0.06, 0.07), (legs.tibia, 0.04, 0.05), (0.04, 0.04, 0.04), (0.04, 0.04, 0.04), (0.10, 0.10, 0.03))
    com = ((0.03, 0, 0), (legs.femur / 2, 0, 0), (legs.tibia / 2, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, -legs.ankle + 0.012))
    for i in range(4):
        prev = f"{root}/trunk"
        for k, (J, ax) in enumerate(legs.joint_frames(i)):
            name = f"leg{i}_{LINKS[k]}"
            rigid(name, LEG_MASS[k], size[k], com[k])
            j = UsdPhysics.RevoluteJoint.Define(stage, f"{root}/joints/leg{i}_{JOINTS[k]}")
            j.CreateBody0Rel().SetTargets([prev])
            j.CreateBody1Rel().SetTargets([f"{root}/{name}"])
            j.CreateAxisAttr("XYZ"[ax])
            j.CreateLocalPos0Attr(Gf.Vec3f(*J[:3, 3].tolist()))
            j.CreateLocalRot0Attr(Gf.Quatf(*_quat_wxyz(J[:3, :3])))
            j.CreateLocalPos1Attr(Gf.Vec3f(0)); j.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
            kp, kd, tau = DRIVE[JOINTS[k]]
            d = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "angular")
            d.CreateTypeAttr("force")
            d.CreateStiffnessAttr(kp * np.pi / 180); d.CreateDampingAttr(kd * np.pi / 180); d.CreateMaxForceAttr(tau)
            preset_joint(j.GetPrim(), q[i, k])
            prev = f"{root}/{name}"
        foot = stage.GetPrimAtPath(prev)
        pad = UsdGeom.Cylinder.Define(stage, f"{prev}/collider")
        pad.CreateRadiusAttr(legs.pad_radius); pad.CreateHeightAttr(0.02); pad.CreateAxisAttr("Z")
        pad.CreatePurposeAttr("guide")
        UsdGeom.XformCommonAPI(pad).SetTranslate(Gf.Vec3d(0, 0, -legs.ankle + 0.01))
        UsdPhysics.CollisionAPI.Apply(pad.GetPrim())
        PhysxSchema.PhysxCollisionAPI.Apply(pad.GetPrim()).CreateContactOffsetAttr(0.004)
        UsdShade.MaterialBindingAPI.Apply(pad.GetPrim()).Bind(rubber, UsdShade.Tokens.weakerThanDescendants, "physics")
        f = PhysxSchema.PhysxForceAPI.Apply(foot)
        f.CreateModeAttr("force"); f.CreateWorldFrameEnabledAttr(False); f.CreateForceAttr(Gf.Vec3f(0, 0, -magnet_n)); f.CreateForceEnabledAttr(True)


class SpiderPuppet:
    """물리 없이 관절값대로 놓는 스파이더 (테이크 재생용)."""

    def __init__(self, stage, root: str, legs: SpiderLegs, vacuum: bool = False):
        from pxr import UsdGeom
        self.legs = legs
        build_spider(stage, root, legs, np.eye(4), np.zeros((4, 6)), physics=False, vacuum=vacuum)
        op = lambda n: UsdGeom.Xformable(stage.GetPrimAtPath(f"{root}/{n}")).GetOrderedXformOps()[0]      # noqa: E731
        self._trunk = op("trunk")
        self._links = [[op(f"leg{i}_{n}") for n in LINKS] for i in range(4)]

    def pose(self, q_legs: np.ndarray, body: np.ndarray):
        from pxr import Gf
        m = lambda T: Gf.Matrix4d(*np.asarray(T, float).T.flatten().tolist())                               # noqa: E731
        self._trunk.Set(m(body))
        for ops, T in zip(self._links, self.legs.frames(body, q_legs)):
            for o, t in zip(ops, T):
                o.Set(m(t))


def preset_joint(prim, rad: float):
    """시작 관절각과 첫 목표를 USD 에 적는다 (첫 물리 스텝부터 그 자세로 버티게)."""
    from pxr import PhysxSchema, UsdPhysics
    s = PhysxSchema.JointStateAPI.Apply(prim, "angular")
    s.CreatePositionAttr(float(np.degrees(rad))); s.CreateVelocityAttr(0.0)
    UsdPhysics.DriveAPI.Get(prim, "angular").CreateTargetPositionAttr(float(np.degrees(rad)))


def mount_arm(stage, trunk: str, arm_root: str, arm_body: str, offset: np.ndarray, q_home: dict[str, float]):
    """팔을 몸통에 붙여 다리와 한 아티큘레이션으로 만든다 (무거운 팔이 조인트로 흔들리지 않게)."""
    from pxr import PhysxSchema, Usd, UsdPhysics
    from .scene import mount_arm_on_base
    mount_arm_on_base(stage, f"{arm_root}/mount_joint", trunk, arm_body, offset)
    p = stage.GetPrimAtPath(arm_body)
    p.RemoveAPI(UsdPhysics.ArticulationRootAPI)
    p.RemoveAPI(PhysxSchema.PhysxArticulationAPI)
    for prim in Usd.PrimRange(stage.GetPrimAtPath(arm_root)):
        if prim.GetName() in q_home:
            preset_joint(prim, q_home[prim.GetName()])


# --------------------------------------------------------------------------- 실행
class IsaacSpider(IsaacBaseAdapter):
    """워크플로우가 쓰는 베이스. move_to 가 게이트를 물리에서 실행한다."""

    def __init__(self, stage, model, root: str, body: np.ndarray):
        from isaacsim.core.experimental.prims import Articulation, RigidPrim
        from pxr import PhysxSchema
        super().__init__(model, f"{root}/trunk")
        self.legs = model.legs
        self.art = Articulation(root)
        self.dof = self.art.get_dof_indices([f"leg{i}_{n}" for i in range(4) for n in JOINTS])
        self.feet = [RigidPrim(f"{root}/leg{i}_foot") for i in range(4)]
        self._force = [PhysxSchema.PhysxForceAPI(stage.GetPrimAtPath(f"{root}/leg{i}_foot")).GetForceAttr() for i in range(4)]
        self._f = np.full(4, model.magnet_force_n)
        self.on = np.ones(4, bool)                    # 자석(진공 밸브) 켬/끔
        self.retries: list[tuple] = []                # 안 붙어서 옮겨 디딘 자리
        self.bad, self.rng, self.misses = np.zeros(4), np.random.default_rng(0), 0      # bad: 녹·스패터에 걸려 더 뜬 틈 [m], misses: 그런 자리를 디딘 횟수
        self.cmd = body.copy()                        # 몸통 명령 자세
        self.on_frame: list = []                      # 걷는 동안 매 프레임 부르는 함수들
        simapp.before_step.append(self.update_magnets)

    def sole(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """발바닥 한가운데 점과 발의 바깥 방향."""
        p, q = self.feet[i].get_world_poses()
        T = _pose_from_pq(_np(p).reshape(3), _np(q).reshape(4))
        return T[:3, 3] - T[:3, 2] * self.legs.ankle, T[:3, 2]

    def foot_gap(self, i: int) -> float:
        """발 둘레 네 곳의 거리 센서로 잰 발바닥~강판 틈 [m]. 안 보이면 inf."""
        return float(np.median(self._ring(i, 4)))

    def _ring(self, i: int, rays: int) -> list[float]:
        from omni.physx import get_physx_scene_query_interface
        q = get_physx_scene_query_interface()
        p, n = self.sole(i)
        x = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
        x /= np.linalg.norm(x)
        d = []
        for a in np.arange(rays) * 2 * np.pi / rays + np.pi / 4:
            o = p + (self.legs.pad_radius + 0.006) * (np.cos(a) * x + np.sin(a) * np.cross(n, x)) + 0.010 * n
            h = q.raycast_closest(tuple(map(float, o)), tuple(map(float, -n)), 0.10)
            d.append(h["distance"] - 0.010 if h["hit"] else np.inf)
        return d

    def sealed(self, i: int) -> bool:
        """압력 센서(진공발): 정한 흡착력의 9할이 찼는가. 자속 센서(자석발, 가정한 장치): 판정에 쓰는 힘이 나오는가."""
        return self._f[i] > (0.9 if self.model.rise_s else 1.0) * self.model.magnet_force_n

    def _air(self, i: int) -> float:
        """자석과 강판 사이의 평균 틈 [m]. 발 둘레에서 재므로 통째로 뜬 만큼은 그대로, 휘거나 기울어 벌어진 만큼은 절반으로 본다."""
        ring = self._ring(i, 8)
        low, mid = max(min(ring), 0.0), float(np.median(ring))
        return (np.inf if np.isinf(mid) else low + max(mid - low, 0.0) / 2) + self.bad[i]

    def update_magnets(self):
        from pxr import Gf
        for i in range(4):
            f = 0.0
            if self.on[i]:
                f = self.model.hold(max(self._ring(i, self.model.seal_rays)) if self.model.seal_rays else self._air(i))
                if self.model.rise_s and f > self._f[i]:
                    f = self._f[i] + (f - self._f[i]) * simapp.FRAME_DT / self.model.rise_s
            if abs(f - self._f[i]) > 0.5:
                self._force[i].Set(Gf.Vec3f(0, 0, -f))
                self._f[i] = f

    def leg_joints(self) -> np.ndarray:
        return _np(self.art.get_dof_positions(dof_indices=self.dof)).reshape(4, 6)

    def command(self, q: np.ndarray, dq: np.ndarray | None = None):
        self.art.set_dof_position_targets(q.reshape(1, -1), dof_indices=self.dof)
        self.art.set_dof_velocity_targets(np.zeros((1, 24)) if dq is None else dq.reshape(1, -1), dof_indices=self.dof)

    def _contact(self, i, _):
        return self.sole(i)[0] if self.foot_gap(i) < TOUCH else None

    def move_to(self, target, dt=0.05):
        surface = self.model.surface_at_pose(target)
        gait = CrawlGait(self.legs, surface, self.model.body_offset_m, self.cmd,
                         feet=np.array([self.sole(i)[0] for i in range(4)]), dt=simapp.FRAME_DT)
        path, last = [], gait.joints()
        for body, _, on in gait.walk(target, self._contact, self.sealed if self.model.rise_s or self.model.check_grip else None):
            for i in np.flatnonzero(on & ~self.on):              # 새로 디딘 발
                miss = self.rng.random() < self.model.miss_rate
                self.bad[i] = self.rng.uniform(0.3e-3, 1.5e-3) if miss else 0.0
                self.misses += miss
            self.on[:] = on
            q = gait.joints()
            self.command(q, (q - last) / simapp.FRAME_DT)
            last = q
            simapp.step()
            path.append(self.true_pose(0.0))
            for f in self.on_frame:
                f()
        self.retries += gait.retries
        self.command(last)
        simapp.step(20)                               # 흔들림이 가라앉을 시간
        self.cmd = gait.body.copy()
        self.model.pose = self.cmd.copy()             # feasibility 가 지금 선 자리로 판정하게
        self.settle_bias()
        return path or [self.true_pose(0.0)]
