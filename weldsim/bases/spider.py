"""구성 ④: 디든 스파이더식 자석발 보행 로봇 + OPTi3.

벽·천장·곡면 강판에 자석발로 붙어서 이동한다.
  - 여기(오프라인): 발마다 접촉면 법선을 써서 '떨어지지 않는가 / 미끄러지지 않는가' 를 정역학으로 판정하고, 게이트로 이동
  - Isaac: 발 강체에 흡착력을 직접 가하고 마찰·접촉은 PhysX 가 푼다 (weldsim/isaac/spider.py)
보행은 스크립트 게이트(spider_legs.CrawlGait). 학습 정책으로 바꿀 때도 move_to 만 바꾸면 된다.
"""

from __future__ import annotations

import numpy as np

from ..surface import PlaneSurface
from .base import OPTI3_MASS_KG, MobileBase, frame
from .spider_legs import CrawlGait, SpiderLegs

G = 9.81
N_CONE = 24                   # 마찰 원뿔을 다각뿔로 근사하는 면 수
# 팔 + 토치 무게중심 (팔 베이스 기준 [m]). URDF 관성으로 계산: 이동 중 = Q_HOME, 용접 중 = 구간 끝을 용접할 때
ARM_COM = {"walk": (0.10, 0.0, 0.40), "weld": (0.26, 0.15, 0.16)}


# 흡착력이 1/4 로 줄어드는 틈 [m]. 자석발 보행 로봇의 실측(전자영구자석, 틈 0 에서 697 N, 1 mm 에서 약 7 %, arXiv 2510.20174)에 맞춘 값. 다른 자석이면 다를 수 있다
GAP0 = 0.36e-3
COAT_M = 20e-6                                 # 강판의 숍 프라이머 두께 [m] (가정값)
RIM = [(r * np.cos(a), r * np.sin(a)) for r in (0.35, 0.61, 0.79, 0.94) for a in np.arange(8) * np.pi / 4]      # 발바닥 원판을 넓이로 고르게 나눈 점


class MagneticSpider(MobileBase):
    name = "spider"
    rise_s = 0.0                               # 붙는 힘이 차는 시간 (진공발만, vacuum.py)
    seal_rays = 0                              # 0: 틈은 네 곳의 가운데 값, 그 외: 둘레를 이만큼 재서 가장 큰 틈

    def __init__(self, body_mass_kg: float = 30.0, magnet_force_n: float = 800.0, friction: float = 0.4,
                 safety_factor: float = 2.0, body_offset_m: float = 0.25, sway_amp_m: float = 0.0005,
                 gravity=(0, 0, -1), surface=None, legs: SpiderLegs | None = None,
                 rated_n: float = 1200.0, coat_m: float = COAT_M, miss_rate: float = 0.0, check_grip: bool = True, **kw):
        """surface: 딛고 다닐 면 (surface.py). None 이면 용접선을 지나는 평면.

        magnet_force_n: 디딘 발마다 실제로 나와야 하는 힘. 설 수 있는지는 이 값으로 판정하고, 걸을 때 이보다 약하게 붙은 발은 옮겨 딛는다.
        rated_n: 자석의 정격 (틈 없는 맨 강판). 프라이머와 휜 면에서 줄어도 위의 힘이 나와야 한다 (grip).
        miss_rate: 디딘 자리가 나빠(녹·스패터) 제대로 안 붙을 확률, 물리 실행에서만. check_grip: 붙은 힘을 확인한 뒤에 다음 발을 떼는가."""
        super().__init__(**kw)
        self.body_mass_kg = body_mass_kg
        self.magnet_force_n, self.rated_n = magnet_force_n, rated_n
        self.coat_m, self.miss_rate, self.check_grip = coat_m, miss_rate, check_grip
        self.friction = friction
        self.safety_factor = safety_factor
        self.body_offset_m = body_offset_m      # 강판 면에서 몸통 원점까지
        self.sway_amp = sway_amp_m
        self.g_dir = np.asarray(gravity, float) / np.linalg.norm(gravity)
        self.surface = surface
        self.legs = legs or SpiderLegs()
        self.walk_log: list[tuple] = []         # 마지막 이동의 (몸통 자세, 다리 관절 4×6, 붙은 발 4)
        self._placed = False
        if np.allclose(self.mount_offset, np.eye(4)):
            self.mount_offset = frame([0.0, 0.0, 0.06], [1, 0, 0], [0, 0, 1])

    def up_vector(self, seam):
        # 용접하는 그 강판 위에 붙어 선다
        return seam.surface_normal

    def surface_at(self, seam):
        return self.surface or PlaneSurface(seam.points[0], seam.surface_normal)

    def surface_at_pose(self, body):
        return self.surface or PlaneSurface(body[:3, 3] - body[:3, 2] * self.body_offset_m, body[:3, 2])

    def approach_pose(self, seam, standoff_m: float = 0.45, side: float = 1.0):
        """용접선 옆 강판 위. 곡면이면 선 자리의 법선이 몸통 위쪽이 된다."""
        T = super().approach_pose(seam, standoff_m, side)
        p, n = self.surface_at(seam).project(T[:3, 3])
        return frame(p + n * self.body_offset_m, T[:3, 0], n)

    def move_to(self, target, dt=0.05):
        """첫 자리는 사람이 붙여 준다. 그다음부터는 한 발씩 걷는다."""
        self.walk_log = []
        if self._placed:
            gait = CrawlGait(self.legs, self.surface_at_pose(target), self.body_offset_m, self.pose)
            self.walk_log = [(body, gait.joints(), on) for body, _, on in gait.walk(target)]
        self._placed = True
        self.pose = target.copy()
        return [b for b, _, _ in self.walk_log] or [target.copy()]

    def hold(self, gap_m: float) -> float:
        """발바닥과 면의 틈 → 흡착력 [N]. 도막은 늘 끼어 있는 틈이다."""
        return self.rated_n / (1 + (max(0.0, gap_m) + self.coat_m) / GAP0) ** 2

    def grip(self, foot: np.ndarray, normal: np.ndarray) -> float:
        """면에 바로 디딘 자석발 하나의 흡착력 [N]. 발바닥은 평평해서 휜 면에서는 가장자리가 뜬다 → 발바닥 넓이로 평균한다."""
        surface = self.surface or PlaneSurface(foot, normal)
        x = np.cross(normal, [1.0, 0, 0] if abs(normal[0]) < 0.9 else [0, 1.0, 0])
        x /= np.linalg.norm(x)
        y = np.cross(normal, x)
        rim = [foot + self.legs.pad_radius * (a * x + b * y) for a, b in RIM]
        return float(np.mean([self.hold(np.dot(p - q, n)) for p, (q, n) in ((p, surface.project(p)) for p in rim)]))

    def adhesion_check(self, body: np.ndarray, feet: np.ndarray, normals: np.ndarray, arm: str = "walk") -> dict:
        """발마다 다른 접촉면 법선으로 보는 정역학 판정. 여유는 안전율까지 나눈 값이라 1 이상이면 합격.

        떨어짐: 네 다리가 똑같이 단단하다고 보고 하중을 나눈 뒤, 가장 세게 당겨지는 발의 흡착력 / 당기는 힘.
        미끄러짐: 발은 흡착력만큼 눌려 있고 면은 마찰 원뿔 안의 힘으로 받친다. 자중을 λ 배로 키우며 힘과 모멘트가
        평형을 이루는 가장 큰 λ (선형계획). 한 발이 먼저 밀려도 나머지가 버티면 λ 는 그만큼 남는다.
        """
        from scipy.optimize import linprog
        feet, normals = np.asarray(feet, float), np.asarray(normals, float)
        arm_com = (body @ self.mount_offset @ np.array([*ARM_COM[arm], 1.0]))[:3]
        load = np.zeros(6)
        for m, c in ((self.body_mass_kg, body[:3, 3]), (OPTI3_MASS_KG + self.tool_mass_kg, arm_com)):
            f = m * G * self.g_dir
            load += np.concatenate([f, np.cross(c - body[:3, 3], f)])
        wrench = [np.vstack([np.eye(3), np.cross(p - body[:3, 3], np.eye(3)).T]) for p in feet]      # 발 힘 → 몸통 렌치 (6×3)
        react = -(np.linalg.pinv(np.hstack(wrench)) @ load).reshape(-1, 3)                           # 면이 발에 주는 힘
        tension = max(0.0, float(-np.einsum("ij,ij->i", react, normals).min()))
        pull = self.magnet_force_n / (self.safety_factor * tension) if tension > 1e-9 else np.inf

        cone = []
        for W, n in zip(wrench, normals):
            x = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
            x /= np.linalg.norm(x)
            a = np.arange(N_CONE)[:, None] * 2 * np.pi / N_CONE
            cone.append(W @ (n + self.friction * (np.cos(a) * x + np.sin(a) * np.cross(n, x))).T)
        hold = sum(W @ (-self.magnet_force_n * n) for W, n in zip(wrench, normals))
        A = np.column_stack([*cone, load])
        r = linprog([0] * (A.shape[1] - 1) + [-1.0], A_eq=A, b_eq=-hold, bounds=(0, None))
        slip = np.inf if r.status == 3 else (0.0 if r.x is None else float(r.x[-1])) / self.safety_factor
        cosang = float(np.dot(normals.mean(axis=0), -self.g_dir))
        orient = "floor" if cosang > 0.7 else ("ceiling" if cosang < -0.7 else "wall")
        return {"ok": min(pull, slip) >= 1, "pull_margin": pull, "slip_margin": slip,
                "orientation": orient, "feet": len(feet)}

    def worst_adhesion(self, body: np.ndarray, surface) -> dict[str, dict]:
        """정지(네 발, 용접 자세)와 보행(한 발 뗌, 네 경우 중 가장 나쁜 값)."""
        feet, normals = self.legs.stand(body, surface)
        gait = CrawlGait(self.legs, surface, self.body_offset_m, body)
        walk = [self.adhesion_check(gait.leaned(body, i), np.delete(feet, i, 0), np.delete(normals, i, 0)) for i in range(4)]
        return {"정지": self.adhesion_check(body, feet, normals, "weld"),
                "보행(한 발 뗌)": min(walk, key=lambda r: min(r["pull_margin"], r["slip_margin"]))}

    def true_pose(self, t):
        T = self.pose.copy()
        T[:3, 3] += T[:3, :3] @ np.array([self.sway_amp * np.sin(9 * t), 0, 0])
        return T

    def feasibility(self, seam):
        issues = []
        for label, r in self.worst_adhesion(self.pose, self.surface_at(seam)).items():
            if not r["ok"]:
                issues.append(f"[{label}/{r['orientation']}] 흡착 부족: 떨어짐 여유 {r['pull_margin']:.2f}, "
                              f"미끄럼 여유 {r['slip_margin']:.2f} (1 이상 필요)")
        return issues
