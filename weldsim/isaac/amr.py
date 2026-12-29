"""바퀴형 AMR(뉴로메카 MOBY-RP V3): USD 모델과 물리에서의 주행.

모양·바퀴 자리·질량은 제조사가 공개한 ROS 모델, 전체 무게는 카탈로그 값이다 (assets/moby/SOURCE.md).
바퀴 넷이 각각 방향을 틀고 굴러, 몸을 돌리지 않고도 옆이나 비스듬히 간다. 용접할 때는 네 바퀴를 그 자리에서 잠근다.
좌표: 몸통 원점 = 네 바퀴 가운데 바닥 점, x = 앞.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..bases.amr import EXTRACTOR_AT, EXTRACTOR_KG, MOBY_KG, MOBY_MOUNT
from ..clearance import read_stl
from ..robot import Q_HOME, load_chain
from ..seam import rot_axis
from . import app as simapp
from .arm_driver import IsaacBaseAdapter, _np
from .dog import grip
from .scene import _xform_from_matrix, add_groove_plates, add_robot_usd, add_triangles, find_arm_root_body, pbr_material, solids
from .spider import _cyl, _hull, mount_arm
from .weld_fx import emissive_material

ROOT = Path(__file__).resolve().parents[2]
MESH = ROOT / "assets" / "moby" / "meshes"
AMR, ARM = "/World/amr", "/World/amr/opti3"
# 아래는 공개 ROS 모델(moby_rp_v3)의 값
WHEELS = {"fl": (0.340, 0.190), "fr": (0.340, -0.190), "rl": (-0.340, 0.190), "rr": (-0.340, -0.190)}
WHEEL_R, STEER_Z = 0.099, 0.212                       # 바퀴 반지름, 방향을 트는 축의 높이 [m]
STEER_KG, WHEEL_KG = 3.257, 11.076
BOTTOM_Z, TOP_Z = 0.2635, 0.4785                      # 아래·위 틀 메시의 원점 높이 [m]
BODY_COM = (0.016, 0.0, 0.221)                        # 두 틀의 무게중심. 모델에 없는 57 kg(배터리 등)은 아래 틀에 있다고 본다 (가정)
COLUMN_UP = 2.3                                       # 기둥이 이음 위로 더 올라가는 길이 [m]
# 여기부터는 주행 제어의 가정값
WHEEL_MU = 0.8
SPEED, TURN = 0.5, 0.8                                # [m/s], [rad/s]
ACCEL, STEER = 0.5, 3.0                               # [m/s²] (회전은 2배 [rad/s²]), 바퀴 방향을 트는 빠르기 [rad/s]


def _look(stage, root: str):
    M = {k: pbr_material(stage, f"{root}/looks/{k}", *v) for k, v in {
        "shell": ((0.74, 0.75, 0.77), 0.0, 0.32), "dark": ((0.022, 0.023, 0.025), 0.0, 0.55), "tyre": ((0.02, 0.02, 0.021), 0.0, 0.8),
        "steel": ((0.45, 0.46, 0.48), 0.9, 0.32), "red": ((0.62, 0.015, 0.012), 0.0, 0.3)}.items()}
    M["led"] = emissive_material(stage, f"{root}/looks/led", (0.10, 1.5, 0.75))
    b = f"{root}/body"
    for name, z in (("Bottom_frame", BOTTOM_Z), ("Top_frame", TOP_Z)):
        tri = read_stl(MESH / f"{name}.stl") + [0, 0, z]
        part, look = solids(tri), np.full(len(tri), "shell", object)
        for k in range(part.max() + 1):
            mine = part == k
            lo, hi = tri[mine].reshape(-1, 3).min(axis=0), tri[mine].reshape(-1, 3).max(axis=0)
            if name == "Bottom_frame" and (hi[2] < 0.20 or lo[2] > 0.255 and hi[2] < 0.32):
                look[mine] = "dark"                   # 밑판, 위아래 덮개 사이의 틈
            elif hi[2] < 0.53 and lo[2] > 0.49 and (hi - lo).max() < 0.05 and np.abs(tri[mine][..., 1]).max() > 0.27:
                look[mine] = "red"                    # 비상정지 버튼
        out = np.linalg.norm(np.maximum(np.abs(tri[..., :2]) - [0.399, 0.249], 0), axis=2) - 0.051
        look[(out.max(axis=1) > 0.002) & (tri[..., 2].max(axis=1) < 0.12)] = "dark"                # 아래 범퍼: 덮개(모서리 반지름 51 mm)보다 바깥으로 나온 면
        for k in set(look):
            add_triangles(stage, f"{b}/{name}_{k}", tri[look == k], M[k])
    for i, (x, y, yaw) in enumerate(((0.408448, -0.256402, -np.pi / 4), (-0.408448, 0.256402, 3 * np.pi / 4))):      # 라이다 (거꾸로 달린다)
        R = rot_axis(np.array([0, 0, 1.0]), yaw) @ np.diag([1.0, -1.0, -1.0])
        add_triangles(stage, f"{b}/lidar{i}", read_stl(MESH / "Sick_Tim771S.stl") @ R.T + [x, y, 0.359], M["dark"])
    for i, (at, size) in enumerate((((0, 0.2995, 0.301), (0.76, 0.003, 0.006)), ((0, -0.2995, 0.301), (0.76, 0.003, 0.006)),
                                    ((0.4495, 0, 0.301), (0.003, 0.46, 0.006)), ((-0.4495, 0, 0.301), (0.003, 0.46, 0.006)))):
        _box(stage, f"{b}/led{i}", at, size, M["led"])
    down = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)      # 바퀴 메시의 축 z → y
    for n, (_, y) in WHEELS.items():
        side = "Left" if y > 0 else "Right"
        add_triangles(stage, f"{root}/steer_{n}/look", read_stl(MESH / f"{side}_rot_motor.stl"), M["steel"])
        tri = read_stl(MESH / f"{side}_wheel.stl")
        part = solids(tri)
        tyre = part == np.argmax([np.ptp(tri[part == k][..., 0]) for k in range(part.max() + 1)])
        add_triangles(stage, f"{root}/wheel_{n}/tyre", tri[tyre] @ down.T, M["tyre"])
        add_triangles(stage, f"{root}/wheel_{n}/hub", tri[~tyre] @ down.T, M["steel"])


def _box(stage, path: str, at, size, look, bevel: float = 0.0):
    """모서리를 bevel 만큼 깎은 상자."""
    s, e = np.array(size) / 2, bevel
    P = [np.array([sx, sy, sz]) * (s - e * np.eye(3)[k]) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1) for k in (range(3) if e else (0,))]
    _hull(stage, path, np.array(P) + at, look)


def _pose_matrix(body: np.ndarray, name: str, steer: float = 0.0, spin: float = 0.0) -> np.ndarray:
    """몸통 자세와 관절각 → 부품 자세. name: body, steer_fl, wheel_fl …"""
    if name == "body":
        return body
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = rot_axis(np.array([0, 0, 1.0]), steer), (*WHEELS[name[-2:]], STEER_Z)
    if name.startswith("wheel"):
        T[:3, :3], T[2, 3] = T[:3, :3] @ rot_axis(np.array([0, 1.0, 0]), spin), WHEEL_R
    return body @ T


PARTS = ["body", *(f"{k}_{n}" for k in ("steer", "wheel") for n in WHEELS)]


def build_amr(stage, pose: np.ndarray, physics: bool = True, root: str = AMR, riser_m: float = 0.0):
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade
    UsdGeom.Xform.Define(stage, root)
    for name in PARTS:
        _xform_from_matrix(UsdGeom.Xform.Define(stage, f"{root}/{name}").GetPrim(), _pose_matrix(pose, name))
    _look(stage, root)
    add_extractor(stage, f"{root}/body/extractor")
    if riser_m:                                       # 팔 밑의 받침대 (무게는 bases/amr.py 의 하중 판정에 넣는다)
        x, _, z = MOBY_MOUNT
        M = pbr_material(stage, f"{root}/looks/riser", (0.45, 0.46, 0.48), 0.9, 0.32)
        for k, (r, h, at) in enumerate(((0.062, riser_m, z + riser_m / 2), (0.085, 0.012, z + 0.006), (0.085, 0.012, z + riser_m - 0.006))):
            _cyl(stage, f"{root}/body/riser{k}", r, h, "Z", (x, 0, at), M)
    if not physics:
        return

    def rigid(name, mass, inertia, com=(0, 0, 0)):
        prim = stage.GetPrimAtPath(f"{root}/{name}")
        UsdPhysics.RigidBodyAPI.Apply(prim)
        PhysxSchema.PhysxRigidBodyAPI.Apply(prim)     # 이유는 scene.add_robot_usd 에
        m = UsdPhysics.MassAPI.Apply(prim)
        m.CreateMassAttr(mass); m.CreateCenterOfMassAttr(Gf.Vec3f(*map(float, com))); m.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float, inertia)))
        m.CreatePrincipalAxesAttr(Gf.Quatf(1, 0, 0, 0))

    def joint(name, axis, a, b, at, stiffness, damping, limit):
        j = UsdPhysics.RevoluteJoint.Define(stage, f"{root}/joints/{name}")
        j.CreateBody0Rel().SetTargets([f"{root}/{a}"]); j.CreateBody1Rel().SetTargets([f"{root}/{b}"])
        j.CreateAxisAttr(axis); j.CreateLocalPos0Attr(Gf.Vec3f(*at)); j.CreateLocalPos1Attr(Gf.Vec3f(0))
        d = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "angular")
        d.CreateTypeAttr("force"); d.CreateStiffnessAttr(stiffness * np.pi / 180); d.CreateDampingAttr(damping * np.pi / 180); d.CreateMaxForceAttr(limit)

    # 몸통 = 카탈로그 무게에서 바퀴 넷을 뺀 것 + 집진기. 관성은 상자로 본다
    kg, ex, com = MOBY_KG - 4 * (STEER_KG + WHEEL_KG), EXTRACTOR_KG, np.array(BODY_COM)
    at = np.array(EXTRACTOR_AT) + [0, 0, 0.295]
    both = (kg * com + ex * at) / (kg + ex)
    box = lambda m, size, c: m / 12 * (np.sum(np.square(size)) - np.square(size)) + m * (np.sum((c - both) ** 2) - (c - both) ** 2)      # noqa: E731
    rigid("body", kg + ex, box(kg, (0.90, 0.60, 0.50), com) + box(ex, (0.21, 0.50, 0.59), at), both)
    hull = UsdGeom.Cube.Define(stage, f"{root}/body/hull")                 # 몸통이 다른 것에 부딪히면 멈추게
    hull.CreateSizeAttr(1.0); hull.CreatePurposeAttr("guide")
    _xform_from_matrix(hull.GetPrim(), np.array([[0.96, 0, 0, 0], [0, 0.66, 0, 0], [0, 0, 0.56, 0.32], [0, 0, 0, 1.0]]))
    UsdPhysics.CollisionAPI.Apply(hull.GetPrim())
    # 루트는 몸통에 직접 건다. 최상위 Xform 에 걸면 PhysX 가 팔 링크를 루트로 골라, 팔 초기각만큼 몸통이 기운다
    top = stage.GetPrimAtPath(f"{root}/body")
    UsdPhysics.ArticulationRootAPI.Apply(top)
    px = PhysxSchema.PhysxArticulationAPI.Apply(top)
    px.CreateEnabledSelfCollisionsAttr(False); px.CreateSolverPositionIterationCountAttr(32); px.CreateSolverVelocityIterationCountAttr(2)
    tyre = UsdShade.Material.Define(stage, f"{root}/looks/tyre_friction")
    p = UsdPhysics.MaterialAPI.Apply(tyre.GetPrim())
    p.CreateStaticFrictionAttr(WHEEL_MU); p.CreateDynamicFrictionAttr(WHEEL_MU); p.CreateRestitutionAttr(0.0)
    PhysxSchema.PhysxMaterialAPI.Apply(tyre.GetPrim()).CreateFrictionCombineModeAttr("min")
    for n, (x, y) in WHEELS.items():
        rigid(f"steer_{n}", STEER_KG, (0.010, 0.010, 0.010))
        spin = 0.5 * WHEEL_KG * WHEEL_R ** 2
        rigid(f"wheel_{n}", WHEEL_KG, (spin / 2, spin, spin / 2))
        c = UsdGeom.Sphere.Define(stage, f"{root}/wheel_{n}/ball")         # 공 모양 충돌체라야 매끄럽게 구르고, 제자리에서 방향을 틀어도 끌리지 않는다
        c.CreateRadiusAttr(WHEEL_R); c.CreatePurposeAttr("guide")
        UsdPhysics.CollisionAPI.Apply(c.GetPrim())
        UsdShade.MaterialBindingAPI.Apply(c.GetPrim()).Bind(tyre, UsdShade.Tokens.weakerThanDescendants, "physics")
        joint(f"turn_{n}", "Z", "body", f"steer_{n}", (x, y, STEER_Z), 4000.0, 200.0, 200.0)
        joint(f"drive_{n}", "Y", f"steer_{n}", f"wheel_{n}", (0, 0, WHEEL_R - STEER_Z), 0.0, 60.0, 60.0)


def add_extractor(stage, path: str):
    """휴대형 고진공 용접 흄 집진기 (보기용 모양. 크기 500×210×590 mm 는 ABICOR BINZEL FES-200 카탈로그, 상표는 넣지 않는다)."""
    from pxr import UsdGeom
    M = {k: pbr_material(stage, f"{path}_looks/{k}", *v) for k, v in {
        "blue": ((0.012, 0.045, 0.22), 0.1, 0.35), "lid": ((0.62, 0.63, 0.62), 0.0, 0.4), "dark": ((0.022, 0.023, 0.025), 0.0, 0.55),
        "steel": ((0.5, 0.5, 0.52), 0.9, 0.3), "strap": ((0.55, 0.23, 0.01), 0.0, 0.7), "glass": ((0.75, 0.76, 0.74), 0.0, 0.1)}.items()}
    _xform_from_matrix(UsdGeom.Xform.Define(stage, path).GetPrim(), _shift(EXTRACTOR_AT))
    _box(stage, f"{path}/case", (0, 0, 0.275), (0.205, 0.50, 0.49), M["blue"], 0.008)
    _box(stage, f"{path}/lid", (0, 0, 0.545), (0.21, 0.50, 0.05), M["lid"], 0.010)
    for i, sy in enumerate((-1, 1)):
        _box(stage, f"{path}/foot{i}", (0, sy * 0.20, 0.015), (0.20, 0.04, 0.03), M["dark"], 0.004)
        _box(stage, f"{path}/grip{i}", (0, sy * 0.10, 0.578), (0.022, 0.022, 0.03), M["dark"], 0.003)
        for j, (x, w) in enumerate(((0.1055, 0.003), (-0.1055, 0.003))):      # 상판에 묶은 띠
            _box(stage, f"{path}/strap{i}{j}", (x, sy * 0.13, 0.285), (w, 0.035, 0.57), M["strap"])
        _box(stage, f"{path}/strap_top{i}", (0, sy * 0.13, 0.5715), (0.214, 0.035, 0.003), M["strap"])
    _box(stage, f"{path}/handle", (0, 0, 0.597), (0.026, 0.24, 0.018), M["dark"], 0.005)
    _cyl(stage, f"{path}/port", 0.034, 0.05, "X", (INLET[0] - 0.02, *INLET[1:]), M["steel"])
    _cyl(stage, f"{path}/gauge_rim", 0.026, 0.012, "X", (0.106, -0.06, 0.45), M["steel"])
    _cyl(stage, f"{path}/gauge", 0.022, 0.014, "X", (0.106, -0.06, 0.45), M["glass"])
    _box(stage, f"{path}/vent", (0, 0.2505, 0.16), (0.12, 0.003, 0.14), M["dark"])


INLET = (0.135, 0.0, 0.36)                            # 집진기 좌표에서 호스가 꽂히는 자리


def _shift(d) -> np.ndarray:
    T = np.eye(4)
    T[:3, 3] = d
    return T


# --------------------------------------------------------------------------- 현장
def build_deck(stage, seams, groove, E: np.ndarray, gap_at=None):
    """제강 공장동 데크 한 칸. 용접할 이음 줄의 양쪽 데크판은 실제 홈이 있는 판으로 바꿔 넣는다 (그 칸만 딛을 수 있다).

    seams: 같은 줄에 있는 이음들. E: BIM → 실제 위치 (건물 전체가 그만큼 어긋나 있다). gap_at: 첫 이음의 실제 루트 간격 (이음 위치 [m] → [mm])."""
    from ..seam import Seam
    from ..site.builder import Site
    from ..site.plant import steel_hall
    from ..site.usd import write
    bay = 12.0
    site = Site(0)
    steel_hall(site, 0.0, 0.0, 3, 3, 0.0, 1.0, "cell", "HALL", close=False)
    ends = np.array([seams[0].points[0], seams[-1].points[-1]])
    mid = np.array([(np.floor(ends[0, 0] / bay) + 0.5) * bay, ends[0, 1]])
    mine = [b for b in site._box if b[2] == "steel" and abs(b[0][0, 3] - mid[0]) < 0.1 and abs(abs(b[0][1, 3] - mid[1]) - bay / 2) < 0.1]
    assert len(mine) == 2, "이음 양쪽의 데크판을 찾지 못함"
    site._box = [b for b in site._box if not any(b is m for m in mine)]
    write(stage, site.at(1.0), "/World/hall")
    _xform_from_matrix(stage.GetPrimAtPath("/World/hall"), E)
    line = Seam(np.array([[mid[0] - bay / 2 + 0.002, *ends[0, 1:]], [mid[0] + bay / 2 - 0.002, *ends[0, 1:]]]), seams[0].surface_normal)
    x0 = ends[0, 0] - line.points[0, 0]
    add_groove_plates(stage, "/World/plate", line, groove, half_width=bay - 0.004, run_out=0.0, T=E, gap_at=gap_at and (lambda s: gap_at(s - x0)))


def setup(seams, groove, rng, E: np.ndarray, model, start=(-2.0, 2.2, 0.6), arm_usd=str(ROOT / "assets" / "opti3.usd"), home=Q_HOME, gap_at=None):
    """데크(또는 철골 기둥) + AMR + 팔. start: 첫 이음 가운데에서 본 (x, y, 방향 [rad]). 기둥이면 model.pose 에서 시작한다.
    반환: (stage, IsaacAMR). 시뮬은 재생 중."""
    from . import scene
    stage = simapp.new_stage_with_physics()
    scene.add_lights(stage)
    scene.add_ground(stage, size=60.0)
    if model.around is None:
        build_deck(stage, seams, groove, E, gap_at)
        T, at = np.eye(4), seams[0].points.mean(axis=0)
        c, s = np.cos(start[2]), np.sin(start[2])
        T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
        T[:3, 3] = (at[0] + start[0], at[1] + start[1], at[2] + groove.depth_mm / 1000 + 0.002)
        T = E @ T
    else:
        ring = seams[0].whole                                 # 이음 아래로는 바닥까지, 위로는 다음 층까지 선 강관 (왼쪽 = 아래)
        add_groove_plates(stage, "/World/plate", ring, groove, half_width=(ring.points[0, 2] - 0.02, COLUMN_UP), T=E)
        T = model.pose.copy()                                 # 바닥은 기둥과 따로다: 현장 오차는 기둥에만 있다
        T[2, 3] += 0.002
    grip(stage)
    build_amr(stage, T, riser_m=model.riser_m)
    add_robot_usd(stage, ARM, arm_usd, T @ model.mount_offset)
    arm_body = find_arm_root_body(stage, ARM)
    mount_arm(stage, f"{AMR}/body", ARM, arm_body, model.mount_offset, dict(zip([j.name for j in load_chain().active], home)))
    simapp.play()
    simapp.step(1)
    base = IsaacAMR(model)
    base.arm_body = arm_body
    simapp.step(60)
    return stage, base


# --------------------------------------------------------------------------- 실행
class IsaacAMR(IsaacBaseAdapter):
    """워크플로우가 쓰는 베이스. move_to: 바퀴 방향 맞추기 → 곧장 가면서 몸도 조금씩 돌리기 → 남은 각 맞추기 → 바퀴 잠금."""

    def __init__(self, model):
        from isaacsim.core.experimental.prims import Articulation
        self.BIAS_M = model.loc_sigma_m
        super().__init__(model, f"{AMR}/body")
        self.art = Articulation(AMR)
        self.turn_dof, self.spin_dof = (self.art.get_dof_indices([f"{k}_{n}" for n in WHEELS]) for k in ("turn", "drive"))
        self.on_frame: list = []
        self._vw, self._steer, self._at = np.zeros(3), np.zeros(4), None      # 몸통 좌표의 속도 (앞, 옆, 회전), 바퀴 방향 목표
        self._brake(True)

    def leg_joints(self) -> np.ndarray:
        """바퀴 방향 4 + 구른 각 4 [rad] (테이크에 남긴다)."""
        return np.concatenate([_np(self.art.get_dof_positions(dof_indices=d)).reshape(4) for d in (self.turn_dof, self.spin_dof)])

    def settle_bias(self):
        self._bias = np.array([*self.model.rng.normal(0, self.BIAS_M, 2), 0.0])          # 바닥 높이는 안다

    def _brake(self, on: bool):
        self.art.set_dof_gains(np.full((1, 4), 1e4 if on else 0.0), np.full((1, 4), 200.0 if on else 60.0), dof_indices=self.spin_dof)
        self.art.set_dof_position_targets(self.leg_joints()[None, 4:], dof_indices=self.spin_dof)
        self.art.set_dof_velocity_targets(np.zeros((1, 4)), dof_indices=self.spin_dof)

    def _wheels(self, vw):
        """몸통 속도 → 바퀴마다의 (방향 [rad], 속도 [m/s]). 거꾸로 굴리는 편이 덜 돌면 그렇게 한다."""
        at = np.array(list(WHEELS.values()))
        v = vw[:2] + vw[2] * np.column_stack([-at[:, 1], at[:, 0]])
        speed = np.linalg.norm(v, axis=1)
        a = self._steer + _wrap(np.where(speed > 1e-4, np.arctan2(v[:, 1], v[:, 0]), self._steer) - self._steer)
        back = np.abs(a - self._steer) > np.pi / 2
        a = np.where(back, a - np.pi * np.sign(a - self._steer), a)
        over = np.abs(a) > np.pi                      # 실물은 ±180도까지만 돈다
        return np.where(over, a - np.pi * np.sign(a), a), np.where(back ^ over, -speed, speed)

    def _step(self, steer, speed):
        self._steer = self._steer + np.clip(steer - self._steer, -STEER * simapp.FRAME_DT, STEER * simapp.FRAME_DT)
        self.art.set_dof_position_targets(self._steer[None], dof_indices=self.turn_dof)
        self.art.set_dof_velocity_targets((speed / WHEEL_R)[None], dof_indices=self.spin_dof)
        simapp.step()
        for f in self.on_frame:
            f()

    def _aim(self, vw):
        """선 채로 바퀴 방향만 먼저 맞춘다."""
        goal, _ = self._wheels(np.asarray(vw, float))
        while np.abs(self._steer - goal).max() > 1e-6 or np.abs(self.leg_joints()[:4] - goal).max() > 0.02:
            self._step(goal, np.zeros(4))

    def _drive(self, vw):
        step = ACCEL * simapp.FRAME_DT * np.array([1.0, 1.0, 2.0])
        self._vw += np.clip(vw - self._vw, -step, step)
        self._step(*self._wheels(self._vw))

    def move_to(self, target, dt=0.05):
        if self._at is not None and np.allclose(self._at, target):
            return [self.measured_pose(0.0)]          # 이미 그 자리
        self._brake(False)
        path = [p for stop in self.model.route(self.measured_pose(0.0), target) for p in self._go(stop)]
        self._brake(True)
        simapp.step(30)
        self.settle_bias()                            # 멈춘 자리에서 새로 잡은 위치 추정
        self._at = target.copy()
        return path

    def _go(self, target):
        T, path = self.measured_pose(0.0), []
        yaw_of = lambda M: np.arctan2(M[1, 0], M[0, 0])                                  # noqa: E731
        slow = lambda x, a: np.sign(x) * np.sqrt(2 * a * abs(x))                         # noqa: E731  남은 거리에서 멈출 수 있는 속도
        goal, yaw0, yaw1 = target[:2, 3], yaw_of(T), yaw_of(target)
        d, turn = goal - T[:2, 3], float(_wrap(yaw1 - yaw0))
        L = np.linalg.norm(d)
        u = d / max(L, 1e-9)

        def velocity(T):                              # 길에서 벗어난 만큼 되돌아오며 간다
            e, yaw = goal - T[:2, 3], yaw_of(T)
            left = float(u @ e)
            v = min(SPEED, slow(max(left, 0.0), 0.6 * ACCEL), TURN * L / max(abs(turn), 1e-6))
            w = turn * v / L + 2.0 * min(1.0, v / 0.1) * float(_wrap(yaw0 + turn * (1 - left / L) - yaw))
            return left, np.array([*(rot_axis(np.array([0, 0, 1.0]), -yaw)[:2, :2] @ (v * (u + np.clip(5.0 * (e - left * u), -0.2, 0.2)))), w])

        def follow(law, done):
            for _ in range(round(60.0 / simapp.FRAME_DT)):
                left, vw = law(self.measured_pose(0.0))
                if done(left):
                    break
                self._drive(vw)
                path.append(self.true_pose(0.0))
            else:
                raise RuntimeError(f"AMR 이 목표에 닿지 못함: 남은 양 {left:.3f} (m 또는 rad)")
            while np.abs(self._vw).max() > 1e-6:      # 다음 동작 전에 멈춘다
                self._drive(np.zeros(3))
        if L > 0.01:
            self._aim(velocity(T)[1])
            follow(velocity, lambda left: left < 0.003)
        rest = lambda T: float(_wrap(yaw1 - yaw_of(T)))                                  # noqa: E731
        if abs(rest(self.measured_pose(0.0))) > 0.01:
            self._aim((0.0, 0.0, 1.0))
            follow(lambda T: (rest(T), np.array([0.0, 0.0, np.clip(slow(rest(T), 0.6 * ACCEL), -TURN, TURN)])), lambda a: abs(a) < 0.004)
        return path


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class AmrPuppet:
    """물리 없이 놓는 AMR (테이크 재생용)."""

    def __init__(self, stage, riser_m: float = 0.0):
        from pxr import UsdGeom
        build_amr(stage, np.eye(4), physics=False, riser_m=riser_m)
        self._op = {n: UsdGeom.Xformable(stage.GetPrimAtPath(f"{AMR}/{n}")).GetOrderedXformOps()[0] for n in PARTS}

    def pose(self, wheels: np.ndarray, body: np.ndarray):
        """wheels: IsaacAMR.leg_joints 의 값."""
        from pxr import Gf
        a = dict(zip(WHEELS, np.reshape(wheels, (2, 4)).T))
        for n, op in self._op.items():
            op.Set(Gf.Matrix4d(*_pose_matrix(body, n, *map(float, a.get(n[-2:], (0.0, 0.0)))).T.flatten().tolist()))
