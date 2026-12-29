"""로봇개(B2 + OPTi3) 보행 학습: Isaac Lab 3.0, rsl_rl PPO. 속도 명령을 따라 걷고 계단을 오르고, 명령이 0 이면 선다.

    cd ~/Simulation/IsaacLab && ./_isaac_sim/python.sh ~/Downloads/weldsim/weldsim_project/scripts/train_dog.py --num_envs 1024 --iters 1500

성적만 재기 (실제 계단 32단을 한꺼번에 여러 대가 오른다. 결과는 logs/dog/eval.jsonl 에 쌓인다):
    … train_dog.py --num_envs 512 --eval logs/dog/<날짜>/model_1999.pt

출력: logs/dog/<날짜>/model_*.pt, 마지막에 policy.npz (실행에 쓸 것은 assets/b2/ 로 옮긴다). 먼저 import_urdf --dog 로 assets/dog_train.usd 를 만든다.

공식 속도 추종 태스크(거친 지형)에서 바꾼 것:
  - 로봇: 팔과 토치까지 18관절이 실제로 달려 있다. 정책은 다리 12개만 움직이고, 팔은 학습 내내 제멋대로 움직이는 외란이다
  - 지형: 파이프랙 계단(단 높이 약 18 cm, 폭 약 27 cm)이 들어가는 계단 비중을 늘림
  - 파이프랙 칸(30 %): 실제 계단(site/plant.stair)과 같은 모양(폭 1.4 m, 양옆은 비어 있음)을 실행할 때와 같은 조종 식으로 오른다
  - 굳음(가라는데 1.5초 동안 5 cm 도 못 감)은 실패로 끝내고 벌점을 준다. 세지 않았을 때 넘어짐 0.7 % 로 좋아 보인 정책이
    실제 계단에서는 여섯 번에 두 번 한 발을 든 채 굳었다
  - 정지 명령 15 %, 서 있을 때 선 자세에서 벗어나면 벌점
  - 물리 1/240 s, 정책 60 Hz: 실행할 때(isaac/dog.py)와 같은 시간 간격
  - 물리가 튄 환경은 바로 끝내고 관측·보상에 범위를 둔다 (없을 때 환경 하나가 튀어 566회에서 가치망이 발산했다)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import warp as wp

wp.config.enable_backward = False

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from isaaclab.app import AppLauncher  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--num_envs", type=int, default=1024)
ap.add_argument("--iters", type=int, default=1500)
ap.add_argument("--resume", default=None, help="이어서 학습할 model_*.pt")
ap.add_argument("--export", default=None, help="학습 없이 이 model_*.pt 를 policy.npz 로 내보낸다")
ap.add_argument("--eval", default=None, help="학습 없이 이 model_*.pt 로 실제 계단을 오르게 하고 성공·굳음·넘어짐을 센다")
ap.add_argument("--noise", action="store_true", help="--eval 에서 관측 잡음을 학습 때처럼 켠다 (실행할 때는 없다)")
ap.add_argument("--nose", type=float, default=0.015, help="--eval 계단의 발판 앞턱 [m] (현장은 0.015)")
ap.add_argument("--seed", type=int, default=None)
ap.add_argument("--film", type=float, default=0.0, help="--export 의 정책이 걷는 학습 장면을 이 시간[s]만큼 찍는다 (renders/K-S6.mp4). 학습 때는 쓰지 않는다")
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
args.enable_cameras = args.film > 0
app = AppLauncher(args).app          # 아래 모듈들이 USD 를 불러오기 전에 Kit 을 먼저 띄워야 한다

import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab_physx.physics import PhysxCfg  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.actuators import ImplicitActuatorCfg  # noqa: E402
from isaaclab.assets import ArticulationCfg  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab.managers import ActionTerm, ActionTermCfg, ManagerTermBase, SceneEntityCfg  # noqa: E402
from isaaclab.managers import RewardTermCfg as RewTerm  # noqa: E402
from isaaclab.managers import TerminationTermCfg as DoneTerm  # noqa: E402
from isaaclab.sensors import patterns  # noqa: E402
from isaaclab.terrains import SubTerrainBaseCfg, TerrainGeneratorCfg  # noqa: E402
from isaaclab import terrains as tg  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402
from isaaclab.utils.math import matrix_from_quat, wrap_to_pi  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, check_rsl_rl_version, create_rsl_rl_runner, handle_deprecated_rsl_rl_cfg  # noqa: E402
from isaaclab_tasks.core.velocity import mdp  # noqa: E402
from isaaclab_tasks.core.velocity.config.go2.agents.rsl_rl_ppo_cfg import UnitreeGo2RoughPPORunnerCfg  # noqa: E402
from isaaclab_tasks.core.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg  # noqa: E402

from weldsim.bases import dog_model as dog  # noqa: E402
from weldsim.robot import Q_HOME  # noqa: E402

ARM = [f"joint{i}" for i in range(6)]
LEG = SceneEntityCfg("robot", joint_names=dog.LEG_JOINTS, preserve_order=True)


class ArmDisturbance(ActionTerm):
    """정책이 모르는 팔 움직임. 2~5 초마다 새 목표(절반은 접은 자세 근처, 절반은 작업 자세 근처)로 천천히 옮긴다."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._ids, _ = self._asset.find_joints(ARM, preserve_order=True)
        n, dev = self.num_envs, self.device
        self._centers = torch.tensor([list(dog.ARM_CARRY), list(Q_HOME)], dtype=torch.float, device=dev)
        self._now = self._centers[0].repeat(n, 1)
        self._goal = self._now.clone()
        self._left = torch.zeros(n, device=dev)
        self._empty = torch.zeros(n, 0, device=dev)

    action_dim = property(lambda self: 0)
    raw_actions = property(lambda self: self._empty)
    processed_actions = property(lambda self: self._now)

    def process_actions(self, actions):
        dt = self._env.step_dt
        self._left -= dt
        i = (self._left <= 0).nonzero().squeeze(-1)
        if len(i):
            k = (torch.rand(len(i), device=self.device) < 0.5).long()
            spread = torch.where(k[:, None] == 0, 0.15, 0.5)
            self._goal[i] = self._centers[k] + spread * (2 * torch.rand(len(i), 6, device=self.device) - 1)
            self._left[i] = 2 + 3 * torch.rand(len(i), device=self.device)
        if args.eval:
            self._goal[:] = self._centers[0]                                          # 실행할 때는 팔을 접고 걷는다
        self._now += torch.clamp(self._goal - self._now, -1.0 * dt, 1.0 * dt)         # 최대 1 rad/s

    def apply_actions(self):
        self._asset.set_joint_position_target_index(target=self._now, joint_ids=self._ids)

    def reset(self, env_ids=None, **_):
        ids = slice(None) if env_ids is None else env_ids
        self._now[ids] = self._goal[ids] = self._centers[0]
        self._left[ids] = 0.0


@configclass
class ArmDisturbanceCfg(ActionTermCfg):
    class_type: type = ArmDisturbance
    asset_name: str = "robot"


def blown_up(env, asset_cfg=SceneEntityCfg("robot")) -> torch.Tensor:
    """걷는 로봇에서 나올 수 없는 속도 (물리가 튐)."""
    d = env.scene[asset_cfg.name].data
    v, w = d.root_lin_vel_b.torch, d.root_ang_vel_b.torch
    return ~((v.norm(dim=1) < dog.MAX_V) & (w.norm(dim=1) < dog.MAX_W))         # NaN 도 걸린다


class frozen(ManagerTermBase):
    """굳음: 가라는 명령이 있는데 제자리다. 기준은 실행할 때(dog.Unstick)와 같다."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._at = torch.full((env.num_envs, 2), 1e6, device=env.device)
        self._still = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids=None, **_):
        ids = slice(None) if env_ids is None else env_ids
        self._at[ids], self._still[ids] = 1e6, 0.0

    def __call__(self, env) -> torch.Tensor:
        xy = env.scene["robot"].data.root_pos_w.torch[:, :2]
        moved = (env.command_manager.get_command("base_velocity")[:, :2].norm(dim=1) < 0.2) | ((xy - self._at).norm(dim=1) > dog.Unstick.MOVED_M)
        self._at = torch.where(moved[:, None], xy, self._at)
        self._still = torch.where(moved, 0.0, self._still + 1)
        return self._still >= dog.Unstick.FRAMES


class RackCommand(mdp.UniformVelocityCommand):
    """파이프랙 칸에서는 무작위 명령 대신 실행할 때와 같은 식(dog.walk_command)으로 통로 끝까지 몬다."""

    def _update_command(self):
        super()._update_command()
        terrain, d = self._env.scene.terrain, self.robot.data
        to_goal = terrain.env_origins[:, :2] - d.root_pos_w.torch[:, :2]
        turn, R = -wrap_to_pi(d.heading_w.torch), matrix_from_quat(d.root_quat_w.torch)
        cmd = torch.stack(dog.walk_command(to_goal[:, 0] + RACK_GOAL, to_goal[:, 1], turn, R[:, 2, 0].abs() + R[:, 0, 2].abs() >= 0.1, torch), 1)
        cmd[:, :2] *= (turn.abs() < 0.5)[:, None]                                     # 아무 방향으로나 태어난다. 먼저 돌아선다
        self.vel_command_b = torch.where((terrain.terrain_types < RACK_COLS)[:, None], cmd, self.vel_command_b)


class BoundedEnv(RslRlVecEnvWrapper):
    """한 스텝 보상을 ±1 로 자른다 (평소 값은 0.03 안팎)."""

    def step(self, actions):
        obs, rew, dones, extras = super().step(actions)
        return obs, torch.nan_to_num(rew, nan=-1.0).clamp(-1.0, 1.0), dones, extras


def robot_cfg() -> ArticulationCfg:
    from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg
    return ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(ROOT / "assets" / ("dog.usd" if args.film else "dog_train.usd")), activate_contact_sensors=True,
            rigid_props=PhysxRigidBodyCfg(max_depenetration_velocity=1.0),
            articulation_props=[PhysxArticulationCfg(enabled_self_collisions=False, solver_position_iteration_count=8,
                                                     solver_velocity_iteration_count=0)]),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, dog.STAND_HEIGHT + 0.03),
            joint_pos={**dict(zip(dog.LEG_JOINTS, dog.stand_joints().tolist())), **dict(zip(ARM, dog.ARM_CARRY.tolist()))}),
        soft_joint_pos_limit_factor=0.95,
        actuators={
            "legs": ImplicitActuatorCfg(joint_names_expr=dog.LEG_JOINTS, stiffness=dog.KP, damping=dog.KD,
                                        effort_limit_sim={".*_(hip|thigh)_joint": 200.0, ".*_calf_joint": 320.0},
                                        velocity_limit_sim={".*_(hip|thigh)_joint": 23.0, ".*_calf_joint": 14.0}),
            "arm": ImplicitActuatorCfg(joint_names_expr=ARM, stiffness=1e4, damping=5e2),
        })


# ---- 파이프랙 칸: 앞마당 → 계단 → 통로. 로봇은 칸의 원점(앞마당)에서 RACK_GOAL 앞까지 간다
RACK_AT, RACK_PAD = 1.0, 2.3                                                          # 원점, 계단 시작 [m]
RACK_STEPS, RACK_GOAL, RACK_COLS = (32, 12.0, 4) if args.eval else (13, 6.0, 6)       # 실제 계단은 32단. 학습 칸(8 m)에는 13단이 들어간다
STEP_RUN, STEP_RISE = 8.5 / 32, 5.75 / 32                                             # 실제 계단의 한 단 [m] (site/plant.pipe_rack)


def rack_tile(difficulty: float, cfg):
    import trimesh
    rise, nose = (lo + difficulty * (hi - lo) for lo, hi in (cfg.step_height, cfg.nose))
    y, x1, top = cfg.size[1] / 2, RACK_PAD + RACK_STEPS * STEP_RUN, RACK_STEPS * rise
    # 겉모양은 현장의 계단(site/plant.stair)과 같고 (발판 두께 40 mm, 막음판보다 튀어나온 앞턱) 속은 채운다.
    # 지형은 면만 있는 메시라서 얇은 발판을 그대로 넣으면 발이 파고들어 걸린다
    span = [(RACK_PAD + i * STEP_RUN - out, x1, 1.4, i * rise + z0, i * rise + z1)
            for i in range(RACK_STEPS) for out, z0, z1 in ((0.003, 0.0, rise - 0.04), (nose, rise - 0.04, rise))]
    span += [(x1, cfg.size[0], 1.8, 0.0, top + 0.012), (0.0, cfg.size[0], cfg.size[1], -1.0, 0.0)]             # 통로, 땅
    tile = []
    for a, b, width, z0, z1 in span:
        T = np.eye(4)
        T[:3, 3] = (a + b) / 2, y, (z0 + z1) / 2
        tile.append(trimesh.creation.box((b - a, width, z1 - z0), T))
    return tile, np.array([RACK_AT, y, 0.0])


@configclass
class RackTileCfg(SubTerrainBaseCfg):
    function = rack_tile
    step_height: tuple[float, float] = (0.10, 0.20)
    nose: tuple[float, float] = (0.003, 0.025)                                        # 앞턱. 없는 계단만 배운 정책은 15 mm 앞턱에 발이 걸렸다


TERRAIN = TerrainGeneratorCfg(
    size=(8.0, 8.0), border_width=20.0, num_rows=10, num_cols=20, horizontal_scale=0.1, vertical_scale=0.005,
    slope_threshold=0.75, use_cache=False, curriculum=True,
    sub_terrains={
        "rack": RackTileCfg(proportion=RACK_COLS / 20),                               # 맨 앞이어야 한다 (RACK_COLS 로 칸을 가려낸다)
        "up": tg.MeshInvertedPyramidStairsTerrainCfg(proportion=0.15, step_height_range=(0.04, 0.21), step_width=0.28,
                                                     platform_width=2.5, border_width=1.0, holes=False),
        "down": tg.MeshPyramidStairsTerrainCfg(proportion=0.20, step_height_range=(0.04, 0.21), step_width=0.28,
                                               platform_width=2.5, border_width=1.0, holes=False),
        "flat": tg.MeshPlaneTerrainCfg(proportion=0.10),
        "boxes": tg.MeshRandomGridTerrainCfg(proportion=0.08, grid_width=0.45, grid_height_range=(0.03, 0.12), platform_width=2.0),
        "rough": tg.HfRandomUniformTerrainCfg(proportion=0.07, noise_range=(0.01, 0.06), noise_step=0.01, border_width=0.25),
        "slope": tg.HfPyramidSlopedTerrainCfg(proportion=0.10, slope_range=(0.0, 0.35), platform_width=2.0, border_width=0.25),
    })
if args.eval:
    TERRAIN = TerrainGeneratorCfg(size=(15.0, 8.0), border_width=20.0, num_rows=1, num_cols=RACK_COLS, use_cache=False, curriculum=True,
                                  sub_terrains={"rack": RackTileCfg(step_height=(STEP_RISE, STEP_RISE), nose=(args.nose, args.nose))})


@configclass
class DogEnvCfg(LocomotionVelocityRoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        feet, body = ".*_foot", "base_link"
        self.scene.num_envs = args.num_envs
        self.scene.robot = robot_cfg()
        self.scene.terrain.terrain_generator = TERRAIN
        self.scene.terrain.max_init_terrain_level = 2
        self.scene.terrain.visual_material = None
        self.scene.sky_light = None
        self.scene.height_scanner.prim_path = "{ENV_REGEX_NS}/Robot/Geometry/base_link"
        self.scene.height_scanner.pattern_cfg = patterns.GridPatternCfg(resolution=dog.SCAN_RES, size=list(dog.SCAN_SIZE))
        # 시간 간격: 실행할 때와 같게
        self.decimation = round(dog.POLICY_DT / dog.PHYSICS_DT)
        self.sim.dt = dog.PHYSICS_DT
        self.sim.render_interval = self.decimation
        self.sim.physics = PhysxCfg(gpu_max_rigid_patch_count=10 * 2 ** 15)
        self.scene.height_scanner.update_period = self.decimation * self.sim.dt
        self.scene.contact_forces.update_period = self.sim.dt
        # 행동·관측: 다리 12개만, LEG_JOINTS 순서
        self.actions.joint_pos = mdp.JointPositionActionCfg(asset_name="robot", joint_names=dog.LEG_JOINTS, preserve_order=True,
                                                            scale=dog.ACTION_SCALE, use_default_offset=True)
        self.actions.arm = ArmDisturbanceCfg()
        o = self.observations.policy
        o.joint_pos.params = {"asset_cfg": LEG}
        o.joint_vel.params = {"asset_cfg": LEG}
        o.actions.params = {"action_name": "joint_pos"}
        for term, lim in ((o.base_lin_vel, dog.MAX_V), (o.base_ang_vel, dog.MAX_W), (o.joint_vel, dog.MAX_DQ)):
            term.clip = (-lim, lim)
        # 명령
        c = self.commands.base_velocity
        c.class_type = RackCommand
        c.rel_standing_envs, c.debug_vis = 0.15, False
        c.ranges.lin_vel_x, c.ranges.lin_vel_y, c.ranges.ang_vel_z = (-0.6, 1.0), (-0.4, 0.4), (-1.0, 1.0)
        # 무작위화
        e = self.events
        e.add_base_mass.params["asset_cfg"].body_names = body
        e.add_base_mass.params.update(mass_distribution_params=(-3.0, 8.0), operation="add", distribution="uniform")
        e.base_com.params["asset_cfg"].body_names = body
        e.base_external_force_torque = None
        e.reset_robot_joints.params.update(position_range=(0.8, 1.2), asset_cfg=LEG)
        e.push_robot.interval_range_s = (5.0, 10.0)                                   # 휘청인 뒤에 굳었다. 더 자주 민다
        e.physics_material.params.update(static_friction_range=(0.5, 1.0), dynamic_friction_range=(0.4, 0.9), make_consistent=True)
        # 보상
        r = self.rewards
        r.track_lin_vel_xy_exp.weight, r.track_ang_vel_z_exp.weight = 1.5, 0.75
        r.feet_air_time.weight, r.feet_air_time.params["threshold"] = 0.1, 0.4
        r.feet_air_time.params["sensor_cfg"].body_names = feet
        r.undesired_contacts.params["sensor_cfg"].body_names = [".*_thigh", ".*_calf"]
        r.undesired_contacts.weight = -0.5
        r.dof_torques_l2.weight, r.dof_torques_l2.params = -5.0e-6, {"asset_cfg": LEG}
        r.dof_acc_l2.weight, r.dof_acc_l2.params = -1.5e-7, {"asset_cfg": LEG}
        r.dof_pos_limits.weight, r.dof_pos_limits.params = -1.0, {"asset_cfg": LEG}
        r.flat_orientation_l2.weight = -0.5
        r.base_height = RewTerm(func=mdp.base_height_l2, weight=-10.0, params={
            "target_height": dog.STAND_HEIGHT - 0.02, "asset_cfg": SceneEntityCfg("robot", body_names=body),
            "sensor_cfg": SceneEntityCfg("height_scanner")})
        r.stand_still = RewTerm(func=mdp.stand_still_joint_deviation_l1, weight=-0.3,
                                params={"command_name": "base_velocity", "asset_cfg": LEG})
        r.hip = RewTerm(func=mdp.joint_deviation_l1, weight=-0.1,
                        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_joint"])})
        self.terminations.base_contact.params["sensor_cfg"].body_names = [body, "link[1-6]"]
        self.terminations.blown_up = DoneTerm(func=blown_up)
        self.terminations.frozen = DoneTerm(func=frozen)
        r.frozen = RewTerm(func=mdp.is_terminated_term, weight=-1.0 / dog.POLICY_DT, params={"term_keys": "frozen"})      # 한 번에 -1
        if args.eval:                                 # 실행할 때와 같은 로봇·마찰·센서. 출발 자리만 조금씩 다르다
            self.episode_length_s, self.curriculum.terrain_levels = 60.0, None
            self.scene.terrain.max_init_terrain_level = 0
            self.observations.policy.enable_corruption = args.noise
            e.add_base_mass = e.base_com = e.push_robot = None
            e.physics_material.params.update(static_friction_range=(0.8, 0.8), dynamic_friction_range=(0.72, 0.72))
            e.reset_robot_joints.params.update(position_range=(1.0, 1.0))
            e.reset_base.params.update(pose_range={"x": (-0.3, 0.3), "y": (-0.15, 0.15), "yaw": (-0.1, 0.1)}, velocity_range={})


def evaluate(env, policy):
    """로봇마다 첫 시도 하나. 통로 위 목표까지 가면 성공. 실패는 이유와 자리를 남긴다."""
    u, names = env.unwrapped, ["base_contact", "frozen", "blown_up", "time_out"]
    robot, start = u.scene["robot"], u.scene.terrain.env_origins
    why = torch.zeros(env.num_envs, dtype=torch.long, device=u.device)                # 0 가는 중, 1 성공, 2~ 실패 이유
    at, took = torch.zeros(env.num_envs, 2, device=u.device), torch.zeros(env.num_envs, device=u.device)
    lean, up_z = torch.zeros_like(took), torch.ones_like(took)                        # 끝난 순간의 기울기 (1 = 똑바로)
    obs = env.get_observations()
    with torch.inference_mode():
        for k in range(round(60.0 / dog.POLICY_DT)):
            pos = robot.data.root_pos_w.torch[:, :3] - start
            up = pos[:, 2] > RACK_STEPS * STEP_RISE                                   # 옆으로 떨어져 바닥으로 간 것은 성공이 아니다
            new = torch.where((why == 0) & up & (pos[:, 0] > RACK_GOAL - 0.3), 1, 0)
            up_z = torch.where(why == 0, matrix_from_quat(robot.data.root_quat_w.torch)[:, 2, 2], up_z)
            obs = env.step(policy(obs))[0]
            for i, n in enumerate(names):
                new = torch.where((why == 0) & (new == 0) & u.termination_manager.get_term(n), i + 2, new)
            at[new > 0], took[new > 0] = pos[new > 0, :2], k * dog.POLICY_DT
            lean[new > 0] = up_z[new > 0]
            why += new
            if (why > 0).all():
                break
    why, at, took = why.cpu().numpy(), at.cpu().numpy(), took.cpu().numpy()
    n, ok = len(why), int((why == 1).sum())
    p, z = ok / n, 1.96                                                               # 성공률의 95 % 구간 (윌슨)
    mid, half = (p + z * z / 2 / n) / (1 + z * z / n), z / (1 + z * z / n) * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n)
    bad = why > 1
    row = {"policy": str(args.eval), "noise": args.noise, "seed": int(u.cfg.seed), "nose_m": args.nose, "n": n, "success": ok, "rate": round(p, 4),
           "ci95": [round(mid - half, 4), round(mid + half, 4)], **{m: int((why == i + 2).sum()) for i, m in enumerate(names)},
           "unfinished": int((why == 0).sum()), "seconds_median": round(float(np.median(took[why == 1])), 1) if ok else None,
           "fail_step": np.ceil((at[bad, 0] + RACK_AT - RACK_PAD) / STEP_RUN).astype(int).tolist(),      # 몸통 중심이 몇 번째 단 위인가
           "fail_side_m": np.round(at[bad, 1], 2).tolist(),
           "fail_s": np.round(took[bad], 1).tolist(), "fail_upright": np.round(lean.cpu().numpy()[bad], 2).tolist(), "fail_why": why[bad].tolist()}
    with (ROOT / "logs" / "dog" / "eval.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("성적:", json.dumps({k: v for k, v in row.items() if not k.startswith("fail")}, ensure_ascii=False), flush=True)


def film(env, policy, seconds: float):
    """학습 환경 그대로를 30 fps 로 찍는다: 한 마리 가까이에서 시작해 전체 격자가 보이게 물러난다."""
    import carb
    import omni.kit.app
    import omni.usd
    from isaaclab_physx.renderers.isaac_rtx_renderer_utils import ensure_isaac_rtx_render_update
    from weldsim.isaac.camera import FilmCamera, VideoWriter
    from weldsim.isaac.shots import render_mode
    cam, s = FilmCamera(omni.usd.get_context().get_stage(), (1920, 1080)), carb.settings.get_settings()
    render_mode(0)
    ground = env.unwrapped.scene.terrain
    ground.terrain_levels[:] = torch.arange(len(ground.terrain_types), device=ground.device) - torch.searchsorted(ground.terrain_types, ground.terrain_types)
    ground.env_origins[:] = ground.terrain_origins[ground.terrain_levels, ground.terrain_types]
    env.unwrapped.reset()
    video = VideoWriter(ROOT / "renders" / "K-S6.mp4", (1920, 1080))
    every, n = round(1 / 30 / dog.POLICY_DT), round(seconds * 30)

    def where():
        x = env.unwrapped.scene["robot"].data.root_pos_w
        return (x if isinstance(x, torch.Tensor) else wp.to_torch(x)).cpu().numpy().copy()
    x, near = where(), np.inf
    c, span = np.median(x, axis=0), float(np.ptp(x[:, :2], axis=0).max())
    c = x[np.argmin(np.linalg.norm(x - c, axis=1))]         # 가운데에 가장 가까운 한 마리에서 시작한다
    obs = env.get_observations()
    with torch.inference_mode():
        for k in range(-60, n * every):                     # 앞의 60 걸음(1초)은 자리 잡는 시간
            u = np.clip(k / (n * every), 0, 1)
            u = u * u * (3 - 2 * u)
            d = 5.0 * (0.40 * span / 5.0) ** u               # 거리가 일정한 비율로 늘어난다
            cam.look(c + [-0.62 * d, -0.60 * d, 0.3 + 0.50 * d], c + [0, 0, 0.3], focal_mm=24)
            obs = env.step(policy(obs))[0]
            if k < -10 or k % every:
                continue
            ensure_isaac_rtx_render_update(force=True)       # 물리 결과를 화면으로 옮긴다. 없으면 USD 의 처음 자세가 그려진다
            s.set("/app/player/playSimulations", False)     # 그리는 동안 물리는 멈춘다
            for _ in range(2):
                omni.kit.app.get_app().update()
            s.set("/app/player/playSimulations", True)
            if k >= 0:
                video.add(cam.frame())
                x = where()[:, :2]
                near = min(near, np.sort(np.linalg.norm(x[:, None] - x[None], axis=-1), axis=1)[:, 1].min())
    video.close()
    print(f"가장 가까운 두 마리 사이 {near:.2f} m", flush=True)
    print("저장:", video.path, video.frames, "프레임", env.num_envs, "환경", flush=True)


def main():
    env_cfg, agent = DogEnvCfg(), UnitreeGo2RoughPPORunnerCfg()
    agent.experiment_name, agent.max_iterations, agent.save_interval = "dog", args.iters, 100
    agent.clip_actions = dog.MAX_ACTION
    agent = handle_deprecated_rsl_rl_cfg(agent, check_rsl_rl_version())
    env_cfg.seed = agent.seed = agent.seed if args.seed is None else args.seed
    log_dir = ROOT / "logs" / "dog" / time.strftime("%Y%m%d_%H%M%S")
    env_cfg.log_dir = str(log_dir)
    if args.film:
        from isaaclab.assets import AssetBaseCfg
        env_cfg.scene.sky_light = AssetBaseCfg(prim_path="/World/sky", spawn=sim_utils.DomeLightCfg(intensity=260.0, color=(0.55, 0.70, 1.0)))
        env_cfg.scene.sun = AssetBaseCfg(prim_path="/World/sun", spawn=sim_utils.DistantLightCfg(intensity=1600.0, angle=0.6, color=(1.0, 0.88, 0.72)),
                                         init_state=AssetBaseCfg.InitialStateCfg(rot=(0.0, 0.42, 0.28, 0.863)))
        env_cfg.scene.terrain.visual_material = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.045, 0.055, 0.07), roughness=0.7)
        grid = env_cfg.scene.terrain.terrain_generator
        grid.num_rows = -(-args.num_envs // grid.num_cols)                       # 한 칸에 한 마리. 로봇끼리는 부딪히지 않게 되어 있어, 한 칸에 여럿이면 몸이 겹친다
        env_cfg.curriculum.terrain_levels = None
    env = BoundedEnv(ManagerBasedRLEnv(cfg=env_cfg), clip_actions=agent.clip_actions)
    runner = create_rsl_rl_runner(env, agent, log_dir=str(log_dir))
    if args.eval or args.export or args.resume:
        runner.load(args.eval or args.export or args.resume, map_location=agent.device)
    if args.eval:
        evaluate(env, runner.get_inference_policy(device=agent.device))
        env.close()
        app.close()
        return
    if args.film:
        film(env, runner.get_inference_policy(device=agent.device), args.film)
        env.close()
        app.close()
        return
    if not args.export:
        runner.learn(num_learning_iterations=agent.max_iterations, init_at_random_ep_len=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    layers = [m for m in runner.alg.actor.mlp if isinstance(m, torch.nn.Linear)]           # 실행 쪽(WalkPolicy)은 numpy 로 계산한다
    np.savez(log_dir / "policy.npz", **{f"{k}{i}": t.detach().cpu().numpy() for i, m in enumerate(layers)
                                        for k, t in (("W", m.weight), ("b", m.bias))})
    obs = env.unwrapped.observation_manager
    (log_dir / "policy.json").write_text(json.dumps({
        "from": args.export or "마지막 반복", "num_envs": args.num_envs, "iters": args.iters,
        "obs": {k: list(v) for k, v in zip(obs.active_terms["policy"], obs.group_obs_term_dim["policy"])},
        "joints": dog.LEG_JOINTS, "kp": dog.KP, "kd": dog.KD, "action_scale": dog.ACTION_SCALE}, ensure_ascii=False, indent=1))
    print("저장:", log_dir, flush=True)
    env.close()
    app.close()


if __name__ == "__main__":
    main()
