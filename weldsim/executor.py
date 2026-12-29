"""실행기: 토치 목표 자세 열 → 실제 아크 점 열.

ArmExecutor 가 접근·홈 찾기·용접·이탈 순서를 정하고, 하위 클래스는 "관절을 이렇게 움직여라"만 구현한다.
  KinematicExecutor        명령한 관절값이 그대로 됨 (Isaac 없이)
  isaac/arm_driver.py      관절 목표를 물리에 보내고 실제 값을 읽음
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import replace

import numpy as np

from .bead import pass_area, pass_levels
from .clearance import ArmBody
from .kinematics import SerialChain
from .robot import URDF, load_chain
from .seam import Seam, torch_trajectory
from .sensor import LaserLine, SeamNotFound, SeamTracker, seam_frame
from .wps import WPS

LIFT_M = 0.08                 # 접근·이탈 높이: BIM 높이 오차 50 mm + 판두께보다 커야 부딪히지 않는다
MOVE_DT = 1 / 60              # 용접이 아닌 이동의 제어 주기
HOLD_S = 0.5                  # 아크를 켜기 전에 시작점에서 멈춰 있는 시간
JOINT_SPEED = 0.8             # 이동 중 최대 관절 속도 [rad/s]
TOOL_SPEED = 0.06             # 하강·스캔 속도 [m/s]
SCAN_M = 0.04                 # 시작 전 레이저로 미리 훑는 길이
SCAN_SPEED = 0.02             # 기둥 모서리까지 미리 훑는 속도 [m/s] (모서리에서 손목이 90도 도는 빠르기가 정한다)
GRIND = -2                    # on_frame 의 arc_pass 값: 그라인딩 중 (아크 점 자리에 버 끝이 온다)
GRIND_FEED, GRIND_STEP_MM = 0.010, 3.0        # 그라인더 이송 속도 [m/s], 한 번에 깎는 깊이 [mm] (가정값)
BURR_M = 0.0035               # 회전 버 반지름 (가정값)
SAFE_M = 0.03                 # 팔과 장애물(기둥, 로봇 몸통) 사이에 남길 거리
GRINDER_STROKE_M, GRINDER_SLIDE_S = 0.060, 0.5      # 그라인더를 올려 두는 높이와 걸리는 시간 (가정값). 내린 채로 용접하면 버가 판을 뚫는다


def grinder_mount(ctwd_m: float) -> np.ndarray:
    """토치 TCP → 내린 회전 버 끝 (z = 모재 쪽). 레이저 반대편 45 mm, 와이어보다 20 mm 길다 (가정값, 질량은 공구 3 kg 에 포함).

    갈아낼 때만 내리고, 그 밖에는 GRINDER_STROKE_M 만큼 올려 둔다."""
    a = np.radians(LaserLine.bracket_deg + 180.0)
    T = np.eye(4)
    T[:3, 3] = 0.045 * np.cos(a), 0.045 * np.sin(a), ctwd_m + 0.020
    return T


class ArmExecutor(ABC):
    def __init__(self, chain: SerialChain, q_home, tracker: SeamTracker | None = None, ik_iters: int = 60):
        self.chain = chain
        self.q_home = np.array(q_home, float)
        self.stow_path = [self.q_home]    # 이동 전에 팔을 접는 순서 (마지막이 접은 자세). 펼 때는 거꾸로
        self.tracker = tracker
        self.ik_iters = ik_iters
        self.on_frame: list = []          # 매 프레임 (t, q, 팔 베이스 자세, 아크 점, arc_pass) 를 받는 함수들
        self.base = None
        self._grinding = False
        self.grinder_out, self._slide_t = 0.0, None       # 그라인더 위치: 0 = 올림, 1 = 내림
        a = -np.radians(LaserLine.bracket_deg)
        self._aim, self._roll = False, np.eye(4)
        self._roll[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
        self.guide = None                 # 학습 정책 (seam_policy.Guide). 없으면 추적기가 보정한다
        self._body = None                 # 팔 겉면의 점들 (clearance.ArmBody). 피할 것이 있는 베이스에서만 만든다
        self._memory = None               # 마지막 용접에서 잰 홈 위치: (계획 용접선, s[m] 의 1차식 계수 2×2 → 옆·법선 [m])
        self._passed = None               # 그 용접에서 지나간 (아크 점들, 관절값들)

    # ---- 하위 클래스가 구현 ----
    @abstractmethod
    def joints(self) -> np.ndarray:
        """실제 관절값."""

    @abstractmethod
    def arm_base_true(self) -> np.ndarray:
        """팔 베이스의 실제 월드 자세."""

    @abstractmethod
    def arm_base_believed(self) -> np.ndarray:
        """로봇이 알고 있는 팔 베이스 자세 (IMU·로컬라이제이션)."""

    @abstractmethod
    def drive(self, q: np.ndarray, dt: float, wps: WPS, arc_pass: int) -> None:
        """관절 목표 q 를 보내고 dt 만큼 시간을 흘린다."""

    def tick(self, dt: float) -> None:
        """시계를 먼저 움직여야 하는 실행기용 (물리 실행기는 drive 안에서 시간이 흐른다)."""

    # ---- 공통 ----
    def arc_point(self, wps: WPS) -> np.ndarray:
        """아크가 닿는 점. 그라인딩 중에는 버 끝."""
        tool = self.arm_base_true() @ self.chain.fk(self.joints())
        return tool[:3, 3] + (0.0 if self._grinding else wps.ctwd_mm / 1000.0) * tool[:3, 2]

    def _notify(self, t: float, wps: WPS, arc_pass: int):
        step = 0.0 if self._slide_t is None else (t - self._slide_t) / GRINDER_SLIDE_S
        self.grinder_out += float(np.clip(self._grinding - self.grinder_out, -step, step))
        self._slide_t = t
        if self.on_frame:
            state = t, self.joints(), self.arm_base_true(), self.arc_point(wps), arc_pass
            for f in self.on_frame:
                f(*state)

    def report(self, wps: WPS) -> None:
        """팔이 쉬는 동안(베이스 이동 중)의 상태를 on_frame 함수들에 알린다."""
        self._notify(self.now(), wps, -1)

    def _solve(self, pose_world: np.ndarray, q: np.ndarray, iters: int | None = None):
        T = np.linalg.inv(self.arm_base_believed()) @ pose_world
        return self.chain.ik(T @ self._roll if self._aim else T, q, iters=iters or self.ik_iters, free_tool_roll=not self._aim)

    def _solve_start(self, pose_world: np.ndarray, q: np.ndarray, path=()):
        """멀리 떨어진 첫 자세. 한 번에 안 풀리면 시작 자세를 바꿔 가며 다시 푼다.

        path: 이어서 갈 길. 자세를 잘못 고르면 중간에 막히므로, 끝까지 갈 수 있는 자세를 고른다."""
        rng, first = np.random.default_rng(0), None
        path = path[::max(1, len(path) // 60)]
        for k in range(40):
            out = self._solve(pose_world, q if k == 0 else self.q_home + rng.normal(0, 0.6, self.chain.dof), iters=300)
            if out[1] and self._follows(path, out[0]) and self._way(out[0]):
                return out
            first = out if first is None or (out[1] and not first[1]) else first
        return first

    def _follows(self, path, q: np.ndarray) -> bool:
        for T in path:
            q, ok, _ = self._solve(T, q)
            if not ok or self._clearance(q, torch=False) < SAFE_M:
                return False
        return True

    def _clearance(self, q: np.ndarray, torch: bool = True) -> float:
        """이 자세에서 팔과 피해야 할 것(기둥, 로봇 몸통) 사이의 거리 [m]. 피할 것이 없는 베이스면 무한대."""
        if getattr(self.base, "gap", None) is None:
            return np.inf
        self._body = self._body or ArmBody(load_chain(), URDF)
        return self.base.gap(self._body.points(q, torch), self.arm_base_believed())

    def _way(self, q_goal: np.ndarray) -> list[np.ndarray]:
        """지금 자세에서 q_goal 까지 들를 관절값들. 곧장 가면 어딘가에 가까워질 때는 접은 자세를 거친다. 안전한 길이 없으면 빈 목록."""
        q0 = self.joints()
        for way in ([q_goal], [self.q_home, q_goal]):
            legs = zip([q0, *way[:-1]], way)
            if getattr(self.base, "gap", None) is None or min(
                    self._clearance(a + (b - a) * u) for a, b in legs for u in np.linspace(0, 1, max(2, int(np.abs(b - a).max() / 0.05)))) >= SAFE_M:
                return way
        return []

    def _aim_for(self, seam: Seam):
        """배관은 진행 방향이 팔 기준으로 계속 돌아간다 → 레이저가 늘 앞을 보게 토치 축 회전까지 정한다."""
        self._aim = seam.normals is not None

    def _look(self, seam: Seam, wps: WPS) -> bool:
        tool = self.chain.fk(self.joints())
        return self.tracker.observe(self.arm_base_true() @ tool, self.arm_base_believed() @ tool, seam,
                                    wps.ctwd_mm / 1000.0)

    def _move_joints(self, q_goal: np.ndarray, wps: WPS):
        way = self._way(q_goal)
        if not way:
            raise RuntimeError("팔이 기둥이나 로봇 몸통에 닿지 않고 갈 길이 없음 — 로봇이 선 자리를 사람이 확인해야 함")
        for q in way:
            self._sweep(q, wps)

    def _sweep(self, q_goal: np.ndarray, wps: WPS):
        q0 = self.joints().copy()
        n = max(2, int(np.ceil(1.5 * np.abs(q_goal - q0).max() / JOINT_SPEED / MOVE_DT)))
        for u in np.linspace(0, 1, n + 1)[1:]:
            self.tick(MOVE_DT)
            self.drive(q0 + (q_goal - q0) * u * u * (3 - 2 * u), MOVE_DT, wps, -1)

    def _wait_grinder(self, q: np.ndarray, wps: WPS):
        """판 위에서, 그라인더가 다 내려가거나 올라갈 때까지 기다린다 (대개 팔이 오는 동안 이미 끝나 있다)."""
        while abs(self.grinder_out - self._grinding) > 1e-9:
            self.tick(MOVE_DT)
            self.drive(q, MOVE_DT, wps, -1)

    def _move_line(self, p0: np.ndarray, p1: np.ndarray, q: np.ndarray, wps: WPS, watch: Seam | None = None):
        """토치를 직선으로. watch 를 주면 움직이며 레이저로 홈을 읽고 목표도 그만큼 보정한다."""
        n = max(2, int(np.ceil(np.linalg.norm(p1[:3, 3] - p0[:3, 3]) / TOOL_SPEED / MOVE_DT)))
        for u in np.linspace(0, 1, n + 1)[1:]:
            self.tick(MOVE_DT)
            T = p0.copy()
            T[:3, 3] += u * (p1[:3, 3] - p0[:3, 3])
            if watch is not None:
                T = self.tracker.correct(T, watch, wps.ctwd_mm / 1000.0)
            q, _, _ = self._solve(T, q)
            self.drive(q, MOVE_DT, wps, -1)
            if watch is not None:
                self._look(watch, wps)
        return q

    def _approach(self, torch_world: np.ndarray, seam: Seam, wps: WPS) -> np.ndarray:
        """시작점 위로 → (센서가 있으면 홈을 찾고 앞부분을 훑음) → 하강."""
        first, n = torch_world[0], seam.normal(0.0)
        above = first.copy()
        above[:3, 3] += n * LIFT_M
        if len(self.stow_path) > 1 and np.abs(self.joints() - self.stow_path[-1]).max() < 0.05:
            for q in self.stow_path[-2::-1]:
                self._move_joints(q, wps)
        q, _, _ = self._solve_start(above, self.q_home, torch_world)
        self._move_joints(q, wps)
        self._wait_grinder(q, wps)
        if self.tracker is None:
            return self._move_line(above, first, q, wps)

        self.tracker.reset()
        self.tracker.expect(wps)
        self.tracker.world.laid = lambda p: pass_area(wps, self._on, seam_frame(seam, p)[0] * 1000)[0]
        _, _, tan, lat = seam_frame(seam, seam.points[0])
        here = above
        for dy in (0.0, 0.04, -0.04, 0.08, -0.08):                       # 시야에 없거나 가장자리에 걸렸으면 옆으로 옮겨 다시 본다
            there = above.copy()
            there[:3, 3] += dy * lat
            if dy:
                q = self._move_line(here, there, q, wps)
            here = there
            if sum([self._look(seam, wps) for _ in range(5)]) >= 3:
                break
        else:
            raise SeamNotFound("레이저로 홈을 찾지 못함 — BIM 위치나 판재를 사람이 확인해야 함")
        # 찾은 위치로 옮기며 내려가고, 앞부분을 훑어 기울기를 구한 뒤 시작점으로 돌아온다
        here[:3, 3] -= self.tracker.correct(here, seam, wps.ctwd_mm / 1000.0)[:3, 3] - here[:3, 3]      # 보정은 내려가는 동안 서서히: 첫 걸음에 한꺼번에 더하면 홈을 지나쳐 튄다
        q = self._move_line(here, first, q, wps, watch=seam)
        ahead = first.copy()
        ahead[:3, 3] += tan * SCAN_M + n * 0.005
        lifted = first.copy()
        lifted[:3, 3] += n * 0.005
        q = self._move_line(lifted, ahead, q, wps, watch=seam)
        q = self._move_line(ahead, lifted, q, wps, watch=seam)
        self.tracker.pacing = seam.normals is not None
        if seam.whole is not None and seam.whole.ring:     # 모서리를 봐야 이음 방향 자리를 안다 → 조각 가운데(모서리)까지 먼저 훑고 온다. 모르고 켜면 앞 구간과의 사이가 빈다
            _, scan = torch_trajectory(seam, replace(wps, travel_speed_mm_s=SCAN_SPEED * 1000, weaving=replace(wps.weaving, pattern="none")),
                                       MOVE_DT, float(np.max(pass_levels(wps, max(self._pass, 0))[0])) + 5.0)
            scan = scan[:len(scan) // 2]
            for T in (*scan, *scan[::-1]):
                self.tick(MOVE_DT)
                q, _, _ = self._solve(self.tracker.correct(T, seam, wps.ctwd_mm / 1000.0), q)
                self.drive(q, MOVE_DT, wps, -1)
                self._look(seam, wps)
        return self._move_line(lifted, first, q, wps, watch=seam)

    def stow(self, base, wps: WPS) -> None:
        """베이스가 움직이기 전에 팔을 접는다."""
        self.base = base
        if np.abs(self.joints() - self.stow_path[-1]).max() > 1e-3:
            for q in self.stow_path:
                self._move_joints(q, wps)

    def _laser_off(self):
        if self.tracker is not None:
            self.tracker.last_profile = None               # 화면·테이크에 옛 측정선이 남지 않게

    def _recall(self, pose: np.ndarray, tip: np.ndarray) -> np.ndarray:
        """방금 용접하며 잰 홈 위치만큼 목표를 옮긴다 (비드로 덮여 레이저로 다시 잴 수 없을 때)."""
        if self._memory is None:
            return pose
        seam, coef = self._memory
        if seam.normals is not None:                       # 휜 이음: 이음 전체를 맞춰 넣은 이동·회전
            return coef @ pose
        s, _, _, lat = seam_frame(seam, tip)
        d = coef @ [s, 1.0]
        out = pose.copy()
        out[:3, 3] += d[0] * lat + d[1] * seam.normal(s)
        return out

    def run(self, base, times, torch_world, wps: WPS, seam: Seam, arc_pass: int = -1, known: bool = False, on: int = 0):
        """seam: 계획(BIM) 용접선. arc_pass: 패스 번호, -1 = 아크 끔. on: 아크를 끄고 지나갈 때, 이미 몇 패스를 쌓았는가. 홈을 못 찾으면 SeamNotFound.

        known: 같은 자리에서 방금 용접한 구간의 일부 → 레이저 대신 그때 잰 홈 위치를 쓴다 (국소 보수).
        """
        self.base, self._pass, self._on = base, arc_pass, max(arc_pass, on)
        self._aim_for(seam)
        dt = float(times[1] - times[0])
        ctwd = wps.ctwd_mm / 1000.0
        track = self.tracker is not None and not known
        tip = torch_world[:, :3, 3] + torch_world[:, :3, 2] * ctwd
        if known:
            self._laser_off()
            self._aim = False                              # 레이저를 안 쓰니 토치 축 회전은 손목이 편한 쪽으로
            torch_world = np.array([self._recall(T, p) for T, p in zip(torch_world, tip)])
            above = torch_world[0].copy()
            above[:3, 3] += seam.normal(0.0) * LIFT_M / 2          # 방금 잰 자리라 BIM 오차만큼 높이 뜰 까닭이 없다
            near = self.joints()
            if self._passed is not None:                   # 방금 이 자리를 지나간 자세에서 시작한다
                near = self._passed[1][np.argmin(np.linalg.norm(self._passed[0] - tip[0], axis=1))]
            q, _, _ = self._solve_start(above, near, torch_world)
            self._move_joints(q, wps)
            self._wait_grinder(q, wps)
            q = self._move_line(above, torch_world[0], q, wps)
        else:
            q = self._approach(torch_world, seam, wps)
        for _ in range(round(HOLD_S / MOVE_DT)):               # 내려오던 움직임이 멎은 뒤에 아크를 켠다
            self.tick(MOVE_DT)
            q, _, _ = self._solve(self.tracker.correct(torch_world[0], seam, ctwd) if track else torch_world[0], q)
            self.drive(q, MOVE_DT, wps, -1)
            if track:
                self._look(seam, wps)
        steer = self.tracker
        if track and self.guide is not None:
            steer = self.guide
            steer.start(base.name, seam, wps, dt)
        arc, shift, went = np.zeros((len(times), 3)), np.zeros((len(times), 3)), np.zeros((len(times), self.chain.dof))
        ik_fail = 0
        t0 = self.now()
        for i in range(len(times)):
            self.tick(dt)
            T = steer.correct(torch_world[i], seam, ctwd) if track else torch_world[i]
            shift[i] = T[:3, 3] - torch_world[i][:3, 3]
            q, ok, _ = self._solve(T, q)
            ik_fail += (not ok)
            self.drive(q, dt, wps, arc_pass)
            arc[i], went[i] = self.arc_point(wps), q
            if track:
                self._look(seam, wps)
        if not known:
            self._passed = arc, went
        info = {"ik_fail_ratio": ik_fail / max(1, len(times)),
                "sim_s": round(self.now() - t0, 3), "planned_s": round(len(times) * dt, 3)}
        if track:
            info |= self.tracker.stats() | ({} if steer is self.tracker else steer.stats())
            fr = [seam_frame(seam, p) for p in tip]
            d = [[np.dot(v, f[3]), np.dot(v, seam.normal(f[0]))] for v, f in zip(shift, fr)]
            self._memory = seam, self.tracker.fit if seam.normals is not None else np.polyfit([f[0] for f in fr], d, 1).T
        elif known:
            info["path"] = "memory"
        self._retract(seam, q, wps)
        return arc, info

    def _retract(self, seam: Seam, q, wps: WPS):
        """이탈: 있던 자리에서 위로."""
        here = self.arm_base_believed() @ self.chain.fk(self.joints())
        up = here.copy()
        up[:3, 3] += seam.normal(seam_frame(seam, here[:3, 3])[0]) * LIFT_M
        self._move_line(here, up, q, wps)

    def grind(self, base, seam: Seam, wps: WPS, top_mm: float) -> dict:
        """용접한 자리를 홈 바닥까지 갈아낸다. seam: 갈아낼 부분의 계획 용접선, top_mm: 지금 비드 높이 [mm]."""
        self.base = base
        self._aim = False                                  # 버는 둥글어서 손목을 어느 쪽으로 돌려도 된다 (레이저를 안 쓴다)
        L = seam.length
        levels = [*np.arange(top_mm - GRIND_STEP_MM, 0.0, -GRIND_STEP_MM), 0.0]
        edge = min(BURR_M, L / 4)                          # 버 반지름만큼 안쪽까지만 가야 정한 범위가 깎인다
        steps = int(np.ceil((L - 2 * edge) / GRIND_FEED / MOVE_DT))
        self._laser_off()
        torch, self.chain = self.chain, SerialChain(self.chain.joints, grinder_mount(wps.ctwd_mm / 1000.0))
        self._grinding = True

        def target(s, h_mm):                               # s: 범위 안에서 0~1
            p, tan = (v[0] for v in seam.sample(np.array([edge + s * (L - 2 * edge)])))
            n = seam.normal(edge + s * (L - 2 * edge))
            T = np.eye(4)
            T[:3, :3] = np.column_stack([tan, np.cross(-n, tan), -n])
            T[:3, 3] = p + n * h_mm / 1000.0
            return self._recall(T, p)
        try:
            above = target(0.0, top_mm + LIFT_M * 500)
            q, _, _ = self._solve_start(above, self.joints(), [target(s, 0.0) for s in np.linspace(0, 1, 20)])
            self._move_joints(q, wps)
            self._wait_grinder(q, wps)
            q = self._move_line(above, target(0.0, top_mm + 1.0), q, wps)
            t0, fail = self.now(), 0
            for k, h in enumerate(levels):
                for u in np.linspace(0, 1, steps + 1)[1:]:
                    self.tick(MOVE_DT)
                    q, ok, _ = self._solve(target(u if k % 2 == 0 else 1 - u, h), q)
                    fail += (not ok)
                    self.drive(q, MOVE_DT, wps, GRIND)
            t1 = self.now()
            self._retract(seam, q, wps)
        finally:
            self.chain, self._grinding = torch, False
        return {"strokes": len(levels), "sim_s": round(t1 - t0, 3), "ik_fail_ratio": fail / (steps * len(levels))}

    @abstractmethod
    def now(self) -> float:
        """시뮬레이션 시각 [s]."""


class KinematicExecutor(ArmExecutor):
    """Isaac 없이: 명령한 관절값이 그대로 된다고 보고, 베이스 오차와 센서 오차만 남긴다."""

    def __init__(self, chain, q_home, tracker=None, ik_iters: int = 60):
        super().__init__(chain, q_home, tracker, ik_iters)
        self.q = self.q_home.copy()
        self.clock = 0.0

    def now(self):
        return self.clock

    def joints(self):
        return self.q

    def arm_base_true(self):
        return self.base.arm_base(self.base.true_pose(self.clock))

    def arm_base_believed(self):
        return self.base.arm_base(self.base.measured_pose(self.clock))

    def tick(self, dt):
        self.clock += dt               # 목표 계산과 채점을 같은 시각의 베이스로 (실제 팔 제어는 ms 단위라 지연이 거의 없다)

    def drive(self, q, dt, wps, arc_pass):
        self.q = q
        self._notify(self.clock, wps, arc_pass)
