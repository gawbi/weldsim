"""로봇개(B2 + OPTi3): 물리에서 걷고, 멈추면 다리를 고정하고 몸통을 낮춰 용접한다.

  걷기   학습한 정책(bases/dog_model.WalkPolicy)이 60 Hz 로 다리 12관절의 목표각을 낸다
  서기   정책을 끄고 같은 관절을 단단한 위치 제어로 잡는다. 발은 디딘 채 몸통만 작업 자세로 옮긴다
         → 용접하는 동안 다리는 정해진 값만 따른다 (학습 모델이 용접에 관여하지 않는다)
몸통 자세는 참값을 쓰지 않는다. 걸을 때는 위치 추정 오차가 든 값, 서 있을 때는 디딘 발과 다리 관절각으로 계산한 값이다.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..bases import dog_model as dog
from ..robot import load_chain
from . import app as simapp
from .arm_driver import IsaacBaseAdapter, _np
from .scene import add_groove_plates, add_robot_usd

ROOT = Path(__file__).resolve().parents[2]
DOG = "/World/dog"
BODY = f"{DOG}/Geometry/base_link"
ARM_BODY = f"{BODY}/link0"
KP_HOLD, KD_HOLD = 1000.0, 40.0                       # 서서 버틸 때의 다리 강성 [Nm/rad], 감쇠 (가정값)
WALK_ITER, HOLD_ITER = 8, 128                         # 물리 풀이 반복 횟수. 걷기는 학습 때와 같게. 서 있을 때 8 이면 풀이가 덜 끝나 다리가 설정보다 몇 배 무르다 (기울기 12도)
SAG_GAIN = 0.01                                       # 몸통을 옮기는 동안 눌린 만큼 되돌리는 비율 [1/프레임]
STAND_MISS_M = 0.02                                   # 작업 자세로 선 뒤 목표에서 이보다 멀면 용접하지 않는다
ENCODER_RAD = 1.7e-4                                  # 다리 관절각 측정 잡음 1σ (0.01도, 가정값)


# --------------------------------------------------------------------------- 현장
def build_rack(stage, seam, groove, E: np.ndarray, gap_at=None):
    """파이프랙 두 칸 + 계단. 용접할 이음 양쪽 바닥판은 실제 홈이 있는 판으로 바꿔 넣는다.

    보이는 부재는 현장 생성기 그대로, 딛는 면(발판·막음판·바닥판)에만 보이지 않는 충돌 상자를 겹친다.
    E: BIM → 실제 위치 (구조물 전체가 그만큼 어긋나 있다). gap_at: 실제 루트 간격 (이음 위치 [m] → [mm])."""
    from pxr import UsdGeom, UsdPhysics
    from ..site.builder import Site
    from ..site.plant import pipe_rack
    from ..site.usd import write
    from .scene import _xform_from_matrix
    site, bay, width = Site(0), 8.0, 10.0
    pipe_rack(site, 0.0, 3 * bay, -(width / 2 - 1.2), 0.0, 1.0, bay=bay, width=width)
    at = seam.points.mean(axis=0)

    def tread(b) -> bool:                             # 통로와 계단의 딛는 면
        T, size, mat, _ = b
        return mat == "galva" and abs(T[1, 3]) < 1.0 and size[1] > 1.0
    plates = [b for b in site._box if tread(b) and abs(abs(b[0][0, 3] - at[0]) - bay / 2) < 0.1 and abs(b[0][2, 3] - at[2]) < 0.05]
    assert len(plates) == 2, "이음 양쪽의 바닥판을 찾지 못함"
    site._box = [b for b in site._box if not any(b is p for p in plates)]
    write(stage, site.at(1.0), "/World/rack")
    _xform_from_matrix(stage.GetPrimAtPath("/World/rack"), E)
    for k, (T, size, _, _) in enumerate(filter(tread, site._box)):
        c = UsdGeom.Cube.Define(stage, f"/World/rack/solid/s{k:03d}")
        c.CreateSizeAttr(1.0)
        M = T.copy()
        M[:3, :3] = T[:3, :3] * size                  # 열마다 크기를 곱한다
        _xform_from_matrix(c.GetPrim(), M)
        c.CreateVisibilityAttr("invisible")
        UsdPhysics.CollisionAPI.Apply(c.GetPrim())
    add_groove_plates(stage, "/World/plate", seam, groove, half_width=bay - 0.004, run_out=(1.8 - seam.length) / 2, T=E, gap_at=gap_at)


def grip(stage, mu: float = 0.8):
    """씬 전체의 마찰. 학습 때 범위(0.5~1.0) 안의 값 (고무 발과 강판, 가정값)."""
    from pxr import UsdPhysics, UsdShade
    m = UsdShade.Material.Define(stage, "/World/grip")
    p = UsdPhysics.MaterialAPI.Apply(m.GetPrim())
    p.CreateStaticFrictionAttr(mu); p.CreateDynamicFrictionAttr(0.9 * mu); p.CreateRestitutionAttr(0.0)
    UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath("/World")).Bind(m, UsdShade.Tokens.weakerThanDescendants, "physics")


def setup(seam, groove, rng, E: np.ndarray, model, start=(-10.0, 0.15, 0.0), usd=str(ROOT / "assets" / "dog.usd"), gap_at=None):
    """파이프랙 + start(바닥의 점)에 선 로봇개. 기본은 계단 앞 지면. 반환: (stage, IsaacDog). 시뮬은 재생 중."""
    from pxr import PhysxSchema, Usd
    from . import scene
    from .spider import preset_joint
    stage = simapp.new_stage_with_physics(dt=dog.PHYSICS_DT)
    scene.add_lights(stage)
    scene.add_ground(stage, size=120.0)
    build_rack(stage, seam, groove, E, gap_at)
    grip(stage)
    T = np.eye(4)
    T[:3, 3] = np.add(start, (0, 0, dog.STAND_HEIGHT + 0.01))
    root = add_robot_usd(stage, DOG, usd, T)
    q0 = dict(zip(dog.LEG_JOINTS, dog.stand_joints())) | dict(zip([j.name for j in load_chain().active], dog.ARM_CARRY))
    for p in Usd.PrimRange(root):
        if p.GetName() in q0:
            preset_joint(p, q0[p.GetName()])
    art = PhysxSchema.PhysxArticulationAPI.Apply(stage.GetPrimAtPath(BODY))
    art.CreateEnabledSelfCollisionsAttr(False)
    art.CreateSolverPositionIterationCountAttr(WALK_ITER)
    art.CreateSolverVelocityIterationCountAttr(0)
    simapp.play()
    simapp.step(1)
    base = IsaacDog(model)
    base.arm_body = ARM_BODY
    simapp.step(60)
    return stage, base


# --------------------------------------------------------------------------- 로봇개
class IsaacDog(IsaacBaseAdapter):
    """워크플로우가 쓰는 베이스. move_to 가 걷기 → 서기 → 몸통 낮추기까지 한다."""
    BIAS_M = 0.01                                     # 걸으며 추정한 위치의 오차 1σ (가정값)

    def __init__(self, model):
        from isaacsim.core.experimental.prims import Articulation
        super().__init__(model, BODY)
        self.art = Articulation(DOG)
        self.dof = self.art.get_dof_indices(dog.LEG_JOINTS)
        self.art.set_dof_gains(np.full((1, 12), dog.KP), np.full((1, 12), dog.KD), dof_indices=self.dof)     # 학습 때와 같게. USD 에 든 값을 믿지 않는다 (300/8 이 들어 있었다)
        self.policy = dog.WalkPolicy()
        self.grid = dog.scan_offsets()
        self.cmd = np.zeros(3)
        self.walking = True
        self.unstuck = 0                              # 걷다 굳어서 풀어 준 횟수
        self.odo: dog.LegOdometry | None = None
        self.on_frame: list = []                      # 걷는 동안 매 프레임 부르는 함수들
        simapp.before_step.append(self._control)

    # ---- 측정 ----
    def leg_joints(self) -> np.ndarray:
        return _np(self.art.get_dof_positions(dof_indices=self.dof)).reshape(12)

    def ground(self, xy: np.ndarray, top: float) -> np.ndarray:
        """점마다 발밑 바닥 높이 (로봇 자신은 빼고). 바닥이 없으면 아주 낮은 값."""
        from omni.physx import get_physx_scene_query_interface
        q, out = get_physx_scene_query_interface(), np.full(len(xy), -1e3)
        for i, (x, y) in enumerate(xy):
            def hit(h, i=i):
                if not h.rigid_body.startswith(DOG):
                    out[i] = max(out[i], h.position[2])
                return True
            q.raycast_all((float(x), float(y), top), (0.0, 0.0, -1.0), 10.0, hit)
        return out

    def measured_pose(self, t):
        if self.odo is not None:                      # 서 있음: 디딘 발 기준
            return self.odo.pose(self.leg_joints() + self.model.rng.normal(0, ENCODER_RAD, 12))
        return super().measured_pose(t)

    # ---- 다리 제어 ----
    def _targets(self, q):
        self.art.set_dof_position_targets(np.asarray(q, float).reshape(1, -1), dof_indices=self.dof)
        self._q_cmd = np.array(q, float)

    def _control(self):
        """매 프레임(60 Hz) 물리보다 먼저: 걷는 중이면 정책이 다음 목표를 낸다."""
        T = self.true_pose(0.0)
        if T[2, 2] < (0.6 if self.walking else 0.94):  # 서 있을 때(20도)도 본다: 통로에서 떨어진 줄 모르고 팔을 움직인 적이 있다
            raise RuntimeError("로봇개가 넘어짐")
        if not self.walking:
            return
        v, w = (_np(x).reshape(3) for x in self.body.get_velocities())
        yaw = np.arctan2(T[1, 0], T[0, 0])
        c, s = np.cos(yaw), np.sin(yaw)
        xy = T[:2, 3] + self.grid @ np.array([[c, s], [-s, c]])
        dq = _np(self.art.get_dof_velocities(dof_indices=self.dof)).reshape(12)
        self._targets(self.policy.act(self.policy.observe(T, v, w, self.cmd, self.leg_joints(), dq, self.ground(xy, T[2, 3] + 1.0))))

    def _stiffen(self, kp, kd):
        """지금 내고 있는 토크를 그대로 유지하면서 강성만 바꾼다 (자세가 튀지 않게)."""
        q = self.leg_joints()
        kp0 = dog.KP if self.walking else KP_HOLD
        torque = kp0 * (self._q_cmd - q)
        self.art.set_dof_gains(np.full((1, 12), kp), np.full((1, 12), kd), dof_indices=self.dof)
        self.art.set_solver_iteration_counts([HOLD_ITER if kp == KP_HOLD else WALK_ITER])
        self._targets(q + torque / kp)

    def _move_body(self, goal: np.ndarray, seconds: float, hold_s: float = 0.0):
        """발을 디딘 채 몸통을 goal 로 옮기고 hold_s 동안 더 맞춘다. 추정 자세 기준.

        다리가 하중에 눌린 만큼을 관절각으로 재서 목표에 조금씩 더해 간다. 빨리 더하면(0.05) 흔들리기 시작한다."""
        start = self.odo.pose(self.leg_joints())
        sag = self._q_cmd - self.leg_joints()         # 하중에 처진 만큼 목표를 앞세운다
        yaw0, yaw1 = (np.arctan2(T[1, 0], T[0, 0]) for T in (start, goal))
        turn = (yaw1 - yaw0 + np.pi) % (2 * np.pi) - np.pi
        q, n = self.leg_joints(), round(seconds / simapp.FRAME_DT)
        tilt = np.array([[np.cos(yaw0), np.sin(yaw0), 0], [-np.sin(yaw0), np.cos(yaw0), 0], [0, 0, 1.0]]) @ start[:3, :3]
        for u in np.arange(1, n + 1 + round(hold_s / simapp.FRAME_DT)) / n:
            sag = np.clip(sag + SAG_GAIN * (q - self.leg_joints()), -0.3, 0.3)
            u = min(u, 1.0)
            u = u * u * (3 - 2 * u)
            a = yaw0 + u * turn
            R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])
            R = R @ _small_rotation(tilt, 1 - u)      # 처음 기울기를 풀며 수평으로
            p = (1 - u) * start[:3, 3] + u * goal[:3, 3]
            q = dog.leg_ik((self.odo.feet - p) @ R, q)
            self._targets(q + sag)
            self._tick()

    def _tick(self):
        simapp.step()
        for f in self.on_frame:
            f()

    def _stand(self, target: np.ndarray):
        """멈춘 자리에서 다리를 고정하고 몸통을 작업 자세로 (높이는 실제로 딛고 있는 바닥에서 잰다)."""
        self._stiffen(KP_HOLD, KD_HOLD)
        self.walking = False
        self.odo = dog.LegOdometry(IsaacBaseAdapter.measured_pose(self, 0.0), self.leg_joints())
        goal = target.copy()
        goal[2, 3] = self.odo.feet[:, 2].mean() - 0.032 + self.model.body_height_m
        self._move_body(goal, 2.5, hold_s=2.0)
        miss = np.linalg.norm(self.odo.pose(self.leg_joints())[:3, 3] - goal[:3, 3])
        if miss > STAND_MISS_M:
            raise RuntimeError(f"작업 자세로 서지 못함: 몸통이 목표에서 {miss * 1000:.0f} mm")

    def _rise(self):
        """작업 자세 → 선 높이 → 정책에 넘긴다."""
        T = self.odo.pose(self.leg_joints())
        T[2, 3] = self.odo.feet[:, 2].mean() - 0.032 + dog.STAND_HEIGHT
        self._move_body(T, 1.5)
        self._stiffen(dog.KP, dog.KD)
        self.odo, self.walking = None, True
        self.policy.reset()
        self.settle_bias()

    def _feet_center(self) -> np.ndarray:
        """네 발의 중심 - 몸통 중심 (월드 xy)."""
        return (self._legs._fk(self.leg_joints()).mean(0) @ self.true_pose(0.0)[:3, :3].T)[:2]

    def move_to(self, target, dt=0.05):
        """target 앞까지 직선으로 걷는다 (계단은 이 직선 위에 있다).

        목표에 맞추는 것은 네 발의 중심이다. 걷다 멈추면 발이 몸통보다 10 cm 쯤 뒤에 남는데, 거기서 몸통만
        목표로 밀면 무게중심이 앞발에 걸려 넘어진다."""
        here = self.measured_pose(0.0)
        if self.odo is not None and np.linalg.norm(here[:3, 3] - target[:3, 3]) < 0.02:
            return [here]                             # 이미 그 자리
        if self.odo is not None:
            self._rise()
        self._legs = dog.LegOdometry(np.eye(4), dog.stand_joints())
        path, aim = [], target.copy()
        for _ in range(5):
            self._walk(aim, path)
            self.cmd[:] = 0
            for _ in range(round(1.0 / simapp.FRAME_DT)):
                self._tick()
            off = target[:2, 3] - super().measured_pose(0.0)[:2, 3] - self._feet_center()
            miss = np.linalg.norm(off)
            if miss < 0.06:
                break
            aim[:2, 3] += 0.5 * off                  # 멈추면서 늘 같은 쪽으로 더 가므로 다음에는 그만큼 옮겨 겨눈다
        else:
            raise RuntimeError(f"발 자리를 못 맞춤: 발 중심이 목표에서 {miss:.2f} m")
        self._stand(target)
        return path

    def _walk(self, target, path):
        yaw1, off, unstick = np.arctan2(target[1, 0], target[0, 0]), self._feet_center(), dog.Unstick()
        for _ in range(round(120.0 / simapp.FRAME_DT)):
            T = super().measured_pose(0.0)
            yaw = np.arctan2(T[1, 0], T[0, 0])
            off += 0.05 * (self._feet_center() - off)  # 걸음마다 흔들리는 값을 고른다 (약 0.3초)
            d = target[:2, 3] - T[:2, 3] - off        # 오차는 목표 방향 기준 (로봇 기준이면 조금만 틀어져도 옆걸음이 커진다)
            ahead, side = np.cos(yaw1) * d[0] + np.sin(yaw1) * d[1], -np.sin(yaw1) * d[0] + np.cos(yaw1) * d[1]
            turn = (yaw1 - yaw + np.pi) % (2 * np.pi) - np.pi
            if abs(ahead) < 0.03 and abs(side) < 0.03 and abs(turn) < 0.06:
                return                                # 남은 몇 cm 는 _stand 가 발을 디딘 채 몸통으로 맞춘다
            was = unstick.count
            self.cmd = unstick(T[:2, 3], np.array(dog.walk_command(ahead, side, turn, abs(T[2, 0]) + abs(T[0, 2]) >= 0.1)))
            self.unstuck += unstick.count - was
            self._tick()
            path.append(self.true_pose(0.0))
        raise RuntimeError(f"목표에 닿지 못함: 앞 {ahead:.3f} 옆 {side:.3f} m, 방향 {turn:.3f} rad, 높이 {T[2, 3]:.2f} m")


def _small_rotation(R: np.ndarray, k: float) -> np.ndarray:
    """작은 회전 R 의 k 배."""
    v = 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) * k
    a = np.linalg.norm(v)
    if a < 1e-9:
        return np.eye(3)
    from ..seam import rot_axis
    return rot_axis(v / a, a)


class DogPuppet:
    """물리 없이 관절값대로 놓는 로봇개 (테이크 재생용). 팔도 같은 USD 안에 있다."""

    def __init__(self, stage, root: str = DOG, usd: str = str(ROOT / "assets" / "dog.usd")):
        from pxr import Usd, UsdGeom
        prim = add_robot_usd(stage, root, usd)
        by = {p.GetName(): p for p in reversed(list(Usd.PrimRange(prim)))}
        self._chains = [dog.leg_chain(n) for n in dog.LEGS] + [load_chain()]
        self._ops = {}
        for c in self._chains:
            for name, _ in c.link_locals(np.zeros(c.dof)):
                xf = UsdGeom.Xformable(by[name])
                xf.ClearXformOpOrder()
                self._ops[name] = xf.AddTransformOp(opSuffix="puppet")
        xf = UsdGeom.Xformable(by["base_link"])
        xf.ClearXformOpOrder()
        self._body = xf.AddTransformOp(opSuffix="puppet")

    def pose(self, q_legs: np.ndarray, q_arm: np.ndarray, body: np.ndarray):
        from pxr import Gf
        m = lambda T: Gf.Matrix4d(*np.asarray(T, float).T.flatten().tolist())            # noqa: E731
        self._body.Set(m(body))
        for c, q in zip(self._chains, [*np.asarray(q_legs).reshape(4, 3), q_arm]):
            for name, T in c.link_locals(q):
                self._ops[name].Set(m(T))
