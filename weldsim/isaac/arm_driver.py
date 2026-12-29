"""Isaac 실행기: 워크플로우의 Executor 를 Isaac Sim 물리로 구현.

접근·홈 찾기·용접 순서는 오프라인과 같은 ArmExecutor 를 쓰고, 여기서는 관절 목표를 실제
아티큘레이션에 보내고 물리에서 읽은 관절값·팔 베이스 자세를 돌려준다
→ 관절 추종 지연, 베이스 반력·흔들림이 경로 오차에 반영된다.
"""

from __future__ import annotations

import numpy as np

from ..executor import ArmExecutor
from ..kinematics import SerialChain
from ..sensor import GrooveWorld
from . import app as simapp


def _np(x) -> np.ndarray:
    return np.asarray(x.numpy() if hasattr(x, "numpy") else x, float)


def _pose_from_pq(p, q_wxyz) -> np.ndarray:
    w, x, y, z = q_wxyz
    R = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = p
    return T


class IsaacArmExecutor(ArmExecutor):
    def __init__(self, articulation: str, base_body: str, chain: SerialChain, q_home, joint_names: list[str], tracker=None,
                 stow_path=None):
        """articulation: 아티큘레이션 루트 경로 (팔 혼자면 팔 루트, 스파이더면 몸통). base_body: 팔 루트 링크 강체.
        stow_path: 팔을 접는 순서. 주면 마지막 자세(접은 상태)에서 시작한다."""
        from isaacsim.core.experimental.prims import Articulation, RigidPrim     # 6.2.0 소스 확인
        super().__init__(chain, q_home, tracker, ik_iters=40)
        self.art = Articulation(articulation)
        self.base_link = RigidPrim(base_body)
        self.dof_idx = self.art.get_dof_indices(joint_names)
        if stow_path is not None:
            self.stow_path = [np.array(q, float) for q in stow_path]
        # 시뮬 시작 상태를 접은 자세로 (관절 0 = 팔을 똑바로 편 자세에서 휘둘러 내려오지 않게)
        self._target = self.stow_path[-1].copy()
        others = self.art.get_dof_position_targets()           # set_dof_positions 는 다른 관절의 목표까지 현재 위치로 바꾼다
        self.art.set_dof_positions(self._target.reshape(1, -1), dof_indices=self.dof_idx)
        self.art.set_dof_position_targets(others)
        self._command(self._target, np.zeros(chain.dof))

    def _command(self, q: np.ndarray, dq: np.ndarray):
        # 속도 목표도 같이 준다: 감쇠 항이 움직임을 끌어당겨 생기는 지연(약 10 ms)을 없앤다
        self.art.set_dof_position_targets(q.reshape(1, -1), dof_indices=self.dof_idx)
        self.art.set_dof_velocity_targets(dq.reshape(1, -1), dof_indices=self.dof_idx)

    def now(self) -> float:
        return simapp.sim_time()

    def joints(self) -> np.ndarray:
        return _np(self.art.get_dof_positions(dof_indices=self.dof_idx)).reshape(-1)

    def arm_base_true(self) -> np.ndarray:
        p, q = self.base_link.get_world_poses()    # (positions, wxyz quats)
        return _pose_from_pq(_np(p).reshape(-1, 3)[0], _np(q).reshape(-1, 4)[0])

    def arm_base_believed(self) -> np.ndarray:
        return self.base.arm_base(self.base.measured_pose(self.now()))

    def run(self, *a, **kw):
        out = super().run(*a, **kw)
        self._command(self._target, np.zeros(self.chain.dof))          # 마지막 속도 목표가 남아 있지 않게
        return out

    def drive(self, q, dt, wps, arc_pass):
        # dt 만큼 시뮬 시간을 흘려야 실제 용접 속도로 움직인다. 프레임 사이는 선형 보간
        n = max(1, round(dt / simapp.FRAME_DT))
        dq = (q - self._target) / (n * simapp.FRAME_DT)
        for k in range(1, n + 1):
            self._command(self._target + (q - self._target) * k / n, dq)
            simapp.step()
            self._notify(self.now(), wps, arc_pass)
        self._target = np.array(q)


class PhysxWorld(GrooveWorld):
    """레이저 센서가 재는 대상: 물리 씬의 충돌 형상 (SeamTracker 의 world).

    비드에는 충돌 형상이 없다 → 물리로 잰 거리 위에, 쌓은 양(laid × melt_yield)으로 구한 비드 윗면을 얹는다. 윗면은 평평하다고 본다.
    shortcut: 휜 이음(기둥)에서는 비드를 얹지 않아 빈 홈으로 보인다. 기둥에도 벌어진 틈을 넣을 때 _cast_curved 처럼 광선을 따라가며 얹는다."""
    MAX_M = 1.0

    @property
    def sees_bead(self) -> bool:
        return self.seam.normals is None

    def cast(self, origin: np.ndarray, dirs: np.ndarray) -> np.ndarray:
        out = self._rays(origin, dirs)
        if self.laid is None or not self.sees_bead:
            return out
        y0, h0, dy, dh, g, level = self._section(origin, dirs)
        with np.errstate(divide="ignore", invalid="ignore"):
            r = (level - h0) / dh
            on_bead = (level > 0) & (r > 0) & (np.abs(y0 + r * dy) <= g.width(level) / 2) & ~(1000 * out <= r)
        return np.where(on_bead, r / 1000, out)

    def _rays(self, origin: np.ndarray, dirs: np.ndarray) -> np.ndarray:
        from omni.physx import get_physx_scene_query_interface
        q = get_physx_scene_query_interface()
        o = tuple(map(float, origin))
        out = np.full(len(dirs), np.nan)
        for i, d in enumerate(dirs):
            h = q.raycast_closest(o, tuple(map(float, d)), self.MAX_M)
            if h["hit"]:
                out[i] = h["distance"]
        return out


class IsaacBaseAdapter:
    """weldsim.bases.* 객체를 감싸서, 베이스의 '실제 자세'를 물리에서 읽게 한다.

    move_to 는 베이스별로 하위 클래스가 구현한다 (스파이더: spider.IsaacSpider).
    로봇이 아는 자세(measured_pose)는 참값 + 자리를 잡을 때마다 새로 생기는 치우침 + 작은 떨림.
    """
    BIAS_M, NOISE_M = 0.002, 0.0001          # 위치 추정 오차 1σ (가정값): 치우침, 떨림

    def __init__(self, model, body_prim_path: str):
        from isaacsim.core.experimental.prims import RigidPrim    # XformPrim 은 USD 값을 읽어 물리보다 늦다
        self.model = model
        self.body = RigidPrim(body_prim_path)
        self.name = model.name
        self.mount_offset = model.mount_offset
        self.settle_bias()

    def settle_bias(self):
        self._bias = self.model.rng.normal(0, self.BIAS_M, 3)

    def __getattr__(self, k):
        return getattr(self.model, k)

    def true_pose(self, t):
        p, q = self.body.get_world_poses()
        return _pose_from_pq(_np(p).reshape(-1, 3)[0], _np(q).reshape(-1, 4)[0])

    def measured_pose(self, t):
        T = self.true_pose(t)
        T[:3, 3] += self._bias + self.model.rng.normal(0, self.NOISE_M, 3)
        return T

    def arm_base(self, base_pose):
        return base_pose @ self.mount_offset
