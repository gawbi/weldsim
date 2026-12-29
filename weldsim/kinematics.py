"""URDF 직렬 체인 정기구학(FK)과 감쇠 최소제곱(DLS) 역기구학(IK).

Isaac Sim 없이 경로가 로봇 작업공간 안에 들어오는지, 관절 한계에 걸리는지
미리 확인하는 용도. Isaac Sim 안에서는 같은 IK 결과를 관절 목표값으로 보내거나,
Isaac Sim 의 Motion Generation 으로 바꿔 쓸 수 있다.

외부 의존성 없이 xml.etree 로 revolute/prismatic/fixed 조인트만 읽는다.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np


def _rpy(r: float, p: float, y: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def _tf(R: np.ndarray, t) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def _axis_angle(axis: np.ndarray, q: float) -> np.ndarray:
    a = axis / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(q) * k + (1 - np.cos(q)) * (k @ k)


@dataclass
class Joint:
    name: str
    jtype: str
    origin: np.ndarray       # 4x4
    axis: np.ndarray
    lower: float
    upper: float
    child: str = ""          # 자식 링크 이름


class SerialChain:
    def __init__(self, joints: list[Joint], tool: np.ndarray | None = None):
        self.joints = joints
        self.active = [j for j in joints if j.jtype in ("revolute", "continuous", "prismatic")]
        self.tool = np.eye(4) if tool is None else tool

    @property
    def dof(self) -> int:
        return len(self.active)

    @property
    def lower(self) -> np.ndarray:
        return np.array([j.lower for j in self.active])

    @property
    def upper(self) -> np.ndarray:
        return np.array([j.upper for j in self.active])

    @classmethod
    def from_urdf(cls, path: str, base_link: str, tip_link: str, tool: np.ndarray | None = None):
        root = ET.parse(path).getroot()
        by_child = {}
        for j in root.findall("joint"):
            by_child[j.find("child").get("link")] = j
        chain = []
        link = tip_link
        while link != base_link:
            if link not in by_child:
                raise ValueError(f"{link} 에서 {base_link} 로 가는 체인이 없음")
            j = by_child[link]
            chain.append(j)
            link = j.find("parent").get("link")
        chain.reverse()
        joints = []
        for j in chain:
            o = j.find("origin")
            xyz = [float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]
            rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
            ax = j.find("axis")
            axis = np.array([float(v) for v in (ax.get("xyz") if ax is not None else "1 0 0").split()])
            lim = j.find("limit")
            jt = j.get("type")
            lo, hi = (-np.pi * 2, np.pi * 2)
            if lim is not None and jt != "continuous":
                lo, hi = float(lim.get("lower", lo)), float(lim.get("upper", hi))
            joints.append(Joint(j.get("name"), jt, _tf(_rpy(*rpy), xyz), axis, lo, hi,
                                j.find("child").get("link")))
        return cls(joints, tool)

    def fk_all(self, q: np.ndarray) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
        """반환: (툴 자세, 각 활성 조인트의 월드축, 각 활성 조인트의 원점)."""
        T = np.eye(4)
        axes, origins = [], []
        k = 0
        for j in self.joints:
            T = T @ j.origin
            if j.jtype in ("revolute", "continuous"):
                axes.append(T[:3, :3] @ j.axis)
                origins.append(T[:3, 3].copy())
                T = T @ _tf(_axis_angle(j.axis, q[k]), [0, 0, 0])
                k += 1
            elif j.jtype == "prismatic":
                axes.append(T[:3, :3] @ j.axis)
                origins.append(None)
                T = T @ _tf(np.eye(3), j.axis * q[k])
                k += 1
        return T @ self.tool, axes, origins

    def fk(self, q: np.ndarray) -> np.ndarray:
        return self.fk_all(q)[0]

    def link_locals(self, q: np.ndarray) -> list[tuple[str, np.ndarray]]:
        """관절마다 (자식 링크 이름, 부모 링크 기준 자세). 화면의 로봇을 관절값대로 놓을 때 쓴다."""
        out, qs = [], iter(q)
        for j in self.joints:
            T = j.origin
            if j.jtype in ("revolute", "continuous"):
                T = T @ _tf(_axis_angle(j.axis, next(qs)), [0, 0, 0])
            elif j.jtype == "prismatic":
                T = T @ _tf(np.eye(3), j.axis * next(qs))
            out.append((j.child, T))
        return out

    def jacobian(self, q: np.ndarray) -> np.ndarray:
        T, axes, origins = self.fk_all(q)
        p = T[:3, 3]
        J = np.zeros((6, self.dof))
        for i, (a, o) in enumerate(zip(axes, origins)):
            if o is None:
                J[:3, i] = a
            else:
                J[:3, i] = np.cross(a, p - o)
                J[3:, i] = a
        return J

    def ik(self, target: np.ndarray, q0: np.ndarray, iters: int = 100, damping: float = 0.05,
           pos_tol: float = 1e-4, rot_tol: float = 1e-3, rot_weight: float = 0.3,
           free_tool_roll: bool = True) -> tuple[np.ndarray, bool, float]:
        """DLS IK. 반환: (q, 수렴여부, 최종 위치오차[m]).

        free_tool_roll: 용접 토치는 노즐 축(z) 둘레 회전이 상관없으므로, 그 회전을 풀어준다.
        """
        q = np.array(q0, float)
        target = np.array(target, float)
        W = np.diag([1, 1, 1, rot_weight, rot_weight, rot_weight])
        for _ in range(iters):
            T = self.fk(q)
            if free_tool_roll:
                zt = target[:3, 2]
                xc = T[:3, 0] - np.dot(T[:3, 0], zt) * zt
                if np.linalg.norm(xc) > 1e-6:
                    xc /= np.linalg.norm(xc)
                    target[:3, :3] = np.column_stack([xc, np.cross(zt, xc), zt])
            dp = target[:3, 3] - T[:3, 3]
            Re = target[:3, :3] @ T[:3, :3].T
            dr = 0.5 * np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
            if np.linalg.norm(dp) < pos_tol and np.linalg.norm(dr) < rot_tol:
                return q, True, float(np.linalg.norm(dp))
            e = W @ np.concatenate([dp, dr])
            J = W @ self.jacobian(q)
            dq = J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(6), e)
            q = np.clip(q + dq, self.lower, self.upper)
        T = self.fk(q)
        err = float(np.linalg.norm(target[:3, 3] - T[:3, 3]))
        return q, False, err
