"""로봇개 모델: Unitree B2 + 장착판 + OPTi3 + 토치를 한 로봇(관절 18개)으로 합친 URDF.

학습(scripts/train_dog.py)과 실행(isaac/dog.py)이 같은 USD 를 쓰도록 관절 기본값·제어 게인도 여기서만 정한다.
B2 를 고른 이유: 팔 10.9 + 토치 3 kg 을 싣고 계단을 올라야 한다. Go2(적재 약 8 kg)로는 모자란다.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..kinematics import SerialChain, _rpy
from ..robot import Q_HOME, URDF as ARM_URDF
from .base import frame

ROOT = Path(__file__).resolve().parents[2]
B2_URDF = ROOT / "assets" / "b2" / "b2.urdf"
POLICY = ROOT / "assets" / "b2" / "policy.npz"        # scripts/train_dog.py 가 내보낸 보행 정책

LEGS = ("FL", "FR", "RL", "RR")
LEG_JOINTS = [f"{leg}_{j}_joint" for leg in LEGS for j in ("hip", "thigh", "calf")]
# 선 자세 [rad]: 무릎을 조금 굽혀 몸통 중심이 바닥에서 약 0.53 m
STAND = {"hip": 0.0, "thigh": 0.75, "calf": -1.5}
STAND_HEIGHT = 0.544                                  # 이 자세의 몸통 중심 높이 [m] (발 반지름 포함)
WORK_HEIGHT = 0.40                                    # 용접할 때는 발을 디딘 채 몸통을 낮춘다 (선 높이에서는 바닥 이음에 팔이 겨우 닿는다)
# 걷는 동안 팔을 뒤로 돌려 접어 둔다 (라이다·등판과 4 cm 이상 떨어짐)
ARM_CARRY = np.array([np.pi, -1.5, 2.75, 0.0, 0.6, 0.0])
ARM_STOW_PATH = [Q_HOME, np.array([np.pi, *Q_HOME[1:]]), ARM_CARRY]        # 앞 → 높이 든 채 뒤로 돌리기 → 접기

# 다리 관절 제어 (가정값). 최대 토크·속도는 URDF 의 값 (200/320 Nm, 23/14 rad/s)
KP, KD = 250.0, 7.0

# 보행 정책의 입출력. 학습과 실행이 같은 값을 써야 한다
POLICY_DT = 1 / 60                                    # 우리 실행기의 프레임과 같다 (물리 4 스텝)
PHYSICS_DT = 1 / 240
MAX_V, MAX_W, MAX_DQ, MAX_ACTION = 5.0, 12.0, 40.0, 10.0   # 정책이 보는 속도 [m/s, rad/s]와 행동의 범위. 평소 걸음은 이 안에 있다
ACTION_SCALE = 0.25                                   # 관절 목표 = 선 자세 + 0.25 x 행동 [rad]
SCAN_RES, SCAN_SIZE, SCAN_OFFSET = 0.1, (1.6, 1.0), 0.5        # 발밑 높이 격자 [m]: 앞뒤 17 x 좌우 11 점

MOUNT_XYZ = (0.10, 0.0, 0.11)                         # 몸통 중심 → 팔 바닥 (등판 위 장착판)
MOUNT_PLATE = (0.22, 0.20, 0.02, 2.0)                 # 장착판 크기 [m], 질량 [kg] (가정값)


def mount_offset() -> np.ndarray:
    return frame(MOUNT_XYZ, [1, 0, 0], [0, 0, 1])


def stand_joints() -> np.ndarray:
    """LEG_JOINTS 순서의 선 자세."""
    return np.array([STAND[n.split("_")[1]] for n in LEG_JOINTS])


# ---------------------------------------------------------------- URDF 합치기
def _xyz_rpy(e) -> tuple[np.ndarray, np.ndarray]:
    o = e.find("origin") if e is not None else None
    v = lambda k: np.array([float(x) for x in (o.get(k, "0 0 0") if o is not None else "0 0 0").split()])     # noqa: E731
    return v("xyz"), _rpy(*v("rpy"))


def _inertial(link):
    """(질량, 무게중심, 무게중심 기준 관성). 링크 좌표."""
    i = link.find("inertial")
    if i is None:
        return 0.0, np.zeros(3), np.zeros((3, 3))
    c, R = _xyz_rpy(i)
    a = {k: float(v) for k, v in i.find("inertia").attrib.items()}
    J = np.array([[a["ixx"], a["ixy"], a["ixz"]], [a["ixy"], a["iyy"], a["iyz"]], [a["ixz"], a["iyz"], a["izz"]]])
    return float(i.find("mass").get("value")), c, R @ J @ R.T


def _add_inertial(link, m, c, J):
    """link 의 관성에 (질량 m, 무게중심 c, 관성 J)를 더한다."""
    m0, c0, J0 = _inertial(link)
    M = m0 + m
    com = (m0 * c0 + m * c) / M
    S = lambda d: (d @ d) * np.eye(3) - np.outer(d, d)                                                        # noqa: E731
    I = J0 + m0 * S(c0 - com) + J + m * S(c - com)                                                            # noqa: E741
    if link.find("inertial") is not None:
        link.remove(link.find("inertial"))
    e = ET.SubElement(link, "inertial")
    ET.SubElement(e, "origin", xyz="{:.6g} {:.6g} {:.6g}".format(*com), rpy="0 0 0")
    ET.SubElement(e, "mass", value=f"{M:.6g}")
    ET.SubElement(e, "inertia", ixx=f"{I[0, 0]:.6g}", ixy=f"{I[0, 1]:.6g}", ixz=f"{I[0, 2]:.6g}",
                  iyy=f"{I[1, 1]:.6g}", iyz=f"{I[1, 2]:.6g}", izz=f"{I[2, 2]:.6g}")


def _merge_fixed(root, keep=("foot",)):
    """고정 관절로 붙은 부품(머리, 꼬리, 감속기 회전자, 센서)을 부모 링크에 합친다. 발은 접촉을 재야 해서 남긴다."""
    links = {x.get("name"): x for x in root.findall("link")}
    for j in list(root.findall("joint")):
        child = links[j.find("child").get("link")]
        if j.get("type") != "fixed" or child.get("name").endswith(keep):
            continue
        parent = links[j.find("parent").get("link")]
        p, R = _xyz_rpy(j)
        m, c, J = _inertial(child)
        if m > 0:
            _add_inertial(parent, m, p + R @ c, R @ J @ R.T)
        if child.get("name").startswith(("head", "tail", "lidar")):          # 몸통 앞뒤 충돌 상자. 회전자 원판은 다리 안에 있다
            for e in child.findall("collision"):
                assert np.allclose(R, np.eye(3))
                o = e.find("origin")
                o.set("xyz", "{:.6g} {:.6g} {:.6g}".format(*(p + _xyz_rpy(e)[0])))
                parent.append(e)
        root.remove(j)
        root.remove(child)


def build_urdf(out: str | Path, visuals: bool = True) -> Path:
    """합친 URDF 를 out 에 쓴다. visuals=False: 학습용 (화면 메시 없이 충돌 형상만)."""
    out = Path(out)
    root = ET.parse(B2_URDF).getroot()
    root.set("name", out.stem)
    _merge_fixed(root)
    body = next(x for x in root.findall("link") if x.get("name") == "base_link")
    sx, sy, sz, m = MOUNT_PLATE
    at = np.array(MOUNT_XYZ) - [0, 0, sz / 2]
    _add_inertial(body, m, at, m / 12 * np.diag([sy ** 2 + sz ** 2, sx ** 2 + sz ** 2, sx ** 2 + sy ** 2]))
    plate = ET.SubElement(body, "visual")
    ET.SubElement(plate, "origin", xyz="{:.6g} {:.6g} {:.6g}".format(*at), rpy="0 0 0")
    ET.SubElement(ET.SubElement(plate, "geometry"), "box", size=f"{sx} {sy} {sz}")
    for e in root.iter("mesh"):
        e.set("filename", str(B2_URDF.parent / e.get("filename")))

    arm = ET.parse(ARM_URDF).getroot()
    for e in arm.iter("mesh"):
        e.set("filename", str(ARM_URDF.parent / e.get("filename")))
    have = {e.get("name") for e in root.findall("material")}
    for e in arm:
        if e.tag != "material" or e.get("name") not in have:
            root.append(e)
    j = ET.SubElement(root, "joint", name="arm_mount", type="fixed")
    ET.SubElement(j, "parent", link="base_link")
    ET.SubElement(j, "child", link="link0")
    ET.SubElement(j, "origin", xyz="{:.6g} {:.6g} {:.6g}".format(*MOUNT_XYZ), rpy="0 0 0")
    if not visuals:
        for x in root.findall("link"):
            for v in x.findall("visual"):
                x.remove(v)
    out.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(out, encoding="utf-8", xml_declaration=True)
    return out


def mass_kg(urdf: str | Path) -> float:
    return sum(_inertial(x)[0] for x in ET.parse(urdf).getroot().findall("link"))


def leg_ik(feet_body: np.ndarray, q0: np.ndarray) -> np.ndarray:
    """몸통 좌표의 네 발 위치 (4,3) → 다리 관절각 12개. q0 에서 시작하는 뉴턴법."""
    q = np.array(q0, float)
    for i, leg in enumerate(LEGS):
        c, x = leg_chain(leg), q[3 * i:3 * i + 3]
        for _ in range(30):
            e = feet_body[i] - c.fk(x)[:3, 3]
            if np.linalg.norm(e) < 1e-7:
                break
            J = c.jacobian(x)[:3]
            x += J.T @ np.linalg.solve(J @ J.T + 1e-8 * np.eye(3), e)
        else:
            raise ValueError(f"{leg} 다리가 닿지 않음: 발 {feet_body[i].round(3)}")
        if np.any(x < c.lower) or np.any(x > c.upper):
            raise ValueError(f"{leg} 다리 관절 한계를 넘음: {x.round(2)}")
    return q


# ---------------------------------------------------------------- 보행 정책
def scan_offsets() -> np.ndarray:
    """발밑 높이 격자의 (앞, 왼쪽) 좌표 [m]. 순서는 Isaac Lab GridPattern(ordering="xy")과 같다."""
    ax = [np.arange(round(s / SCAN_RES) + 1) * SCAN_RES - s / 2 for s in SCAN_SIZE]
    gx, gy = np.meshgrid(*ax, indexing="xy")
    return np.column_stack([gx.ravel(), gy.ravel()])


class WalkPolicy:
    """학습한 신경망(ELU 다층 퍼셉트론)을 numpy 로 계산한다. 관측 순서는 train_dog.py 의 환경과 같다."""

    def __init__(self, path: str | Path = POLICY):
        with np.load(path) as d:
            n = len([k for k in d.files if k.startswith("W")])
            self.layers = [(d[f"W{i}"], d[f"b{i}"]) for i in range(n)]
        self.default = stand_joints()
        self.reset()

    def reset(self):
        self.last = np.zeros(12)

    def observe(self, T: np.ndarray, v: np.ndarray, w: np.ndarray, cmd, q, dq, ground_z: np.ndarray) -> np.ndarray:
        """T, v, w: 몸통의 자세·속도·각속도(월드). cmd: (앞, 왼쪽 [m/s], 회전 [rad/s]). ground_z: scan_offsets 점마다의 바닥 높이."""
        R = T[:3, :3]
        return np.concatenate([np.clip(R.T @ v, -MAX_V, MAX_V), np.clip(R.T @ w, -MAX_W, MAX_W), -R[2], cmd,
                               q - self.default, np.clip(dq, -MAX_DQ, MAX_DQ), self.last,
                               np.clip(T[2, 3] - ground_z - SCAN_OFFSET, -1.0, 1.0)])

    def act(self, obs: np.ndarray) -> np.ndarray:
        """관절 목표각 [rad] (LEG_JOINTS 순서)."""
        x = obs
        for i, (W, b) in enumerate(self.layers):
            x = W @ x + b
            if i < len(self.layers) - 1:
                x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))          # ELU
        self.last = x = np.clip(x, -MAX_ACTION, MAX_ACTION)
        return self.default + ACTION_SCALE * x


SPEED, STAIR_SPEED = 0.6, 0.45                        # [m/s]


def walk_command(ahead, side, turn, tilted, xp=np):
    """목표까지 남은 앞·옆 거리 [m](목표 방향 기준)와 방향 차이 [rad] → 정책에 줄 (앞, 왼쪽, 회전) 명령.

    학습(xp=torch, 로봇 수천 대)과 실행(numpy, 한 대)이 같은 식을 쓴다. tilted: 몸이 기울었다 = 계단이다."""
    def creep(v, tol=0.03, least=0.22):               # 정책은 아주 느린 명령(0.15)에는 서 버린다. 허용 오차 밖이면 최소 속도로 부른다
        return xp.where((abs(v) >= least) | (abs(v) < 1.2 * tol), v, least * xp.sign(v))
    vx = xp.minimum(xp.clip(creep(1.2 * ahead), -0.4, SPEED), xp.where(tilted, STAIR_SPEED, SPEED))
    vy = xp.clip(creep(1.2 * side), -0.25, 0.25)
    c, n = xp.cos(turn), xp.sin(turn)                 # 목표 방향 → 로봇 방향
    return c * vx - n * vy, n * vx + c * vy, xp.clip(1.5 * turn, -0.6, 0.6)


class Unstick:
    """걷다가 굳은 것을 풀어 준다.

    보행 정책은 기억이 없어 같은 관측에 같은 답을 낸다. 한 발을 든 채 멈추면 관측도 멈춰서 스스로 못 나온다.
    굳은 것을 알아채면 명령을 잠깐 RELEASE 로 바꿔 관측을 흔든다."""
    FRAMES, MOVED_M, REST, LIMIT = 90, 0.05, 60, 5      # 60 Hz 프레임. 정상 걸음은 1.5초에 0.2 m 넘게 간다 (실측)
    RELEASE = (0.0, 0.0, 0.0)

    def __init__(self):
        self.at, self.still, self.rest, self.count = None, 0, 0, 0

    def __call__(self, xy: np.ndarray, cmd: np.ndarray) -> np.ndarray:
        """이번 프레임에 정책에 줄 명령."""
        if self.rest:
            self.rest -= 1
            return np.array(self.RELEASE)
        if self.at is None or np.hypot(*cmd[:2]) < 0.2 or np.linalg.norm(xy - self.at) > self.MOVED_M:
            self.at, self.still = np.array(xy), 0
            return cmd
        self.still += 1
        if self.still >= self.FRAMES:
            if self.count == self.LIMIT:
                raise RuntimeError(f"걷다 굳음: {self.LIMIT}번 풀어도 못 나아감")
            self.count, self.rest, self.at = self.count + 1, self.REST, None
        return cmd


class LegOdometry:
    """서 있는 동안의 몸통 자세 추정: 디딘 발은 움직이지 않는다고 보고 다리 관절각으로 계산한다.

    시작 자세(T0)에 든 위치 추정 오차는 그대로 남고, 그 뒤의 흔들림만 따라간다. 실제 로봇이 할 수 있는 측정이다."""

    def __init__(self, T0: np.ndarray, q0: np.ndarray):
        self.legs = [leg_chain(n) for n in LEGS]
        self.feet = self._fk(q0) @ T0[:3, :3].T + T0[:3, 3]

    def _fk(self, q) -> np.ndarray:
        return np.array([c.fk(np.asarray(q)[3 * i:3 * i + 3])[:3, 3] for i, c in enumerate(self.legs)])

    def pose(self, q: np.ndarray) -> np.ndarray:
        """네 발 점을 겹치는 강체 변환 (Kabsch)."""
        P, F = self._fk(q), self.feet
        p, f = P.mean(0), F.mean(0)
        U, _, Vt = np.linalg.svd((P - p).T @ (F - f))
        R = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, f - R @ p
        return T


@lru_cache
def leg_chain(leg: str, urdf: str | Path = B2_URDF) -> SerialChain:
    """몸통 → 발 (발 공의 중심)."""
    return SerialChain.from_urdf(str(urdf), "base_link", f"{leg}_foot")

