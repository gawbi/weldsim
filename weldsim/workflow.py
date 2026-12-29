"""1~6단계 용접 워크플로우 상태머신.

  WPS 검증 → PQR(조건 탐색) → 용접사(로봇) 자격 → [구간마다]
      베이스 이동 → 안착/흡착 확인 → 용접(다층) → 검사 → (불합격: 보수→재검사) → 기록

베이스(AMR/로봇개/스파이더)와 실행기(오프라인/Isaac)는 바꿔 끼운다.
실행기(executor)는 '토치 목표 자세 열 → 실제 아크 점 열'을 돌려주는 객체다.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field, replace
from enum import Enum, auto
from typing import Protocol

import numpy as np

from .bases.base import MobileBase
from . import fill
from .bead import Bead, build_bead, inject_defects, bead_cross_section, pass_area, pass_levels
from .fill import CannotFill
from .groove import groove_of
from .inspection import DEFAULT_ACCEPTANCE, InspectionResult, inspect
from .records import WeldRecord
from .seam import Seam, torch_trajectory, travel, seam_points_from_poses
from .sensor import SeamNotFound, _nearest, seam_frame
from .wps import WPS


class CannotStand(RuntimeError):
    """베이스가 그 자리에 설 수 없음 → 팔을 움직이기 전에 멈춘다."""


def blocking(issues: list[str]) -> list[str]:
    """feasibility 가 돌려준 것 중 작업을 막는 것."""
    return [x for x in issues if "초과" in x or "부족" in x]


class State(Enum):
    WPS_CHECK = auto()
    PQR = auto()
    QUALIFY = auto()
    MOVE_BASE = auto()
    SETTLE = auto()
    WELD = auto()
    INSPECT = auto()
    REPAIR = auto()
    RECORD = auto()
    DONE = auto()
    ABORT = auto()


class Executor(Protocol):
    def run(self, base: MobileBase, times: np.ndarray, torch_world: np.ndarray, wps: WPS,
            seam: Seam, arc_pass: int = -1, known: bool = False) -> tuple[np.ndarray, dict]:
        """토치 목표(월드, 계획 기준) → 실제 아크 점(월드, N×3), 부가정보.

        seam: 계획 용접선. arc_pass: 패스 번호, -1 = 아크 끔. known: 방금 잰 홈 위치를 쓴다. 홈을 못 찾으면 SeamNotFound."""

    def grind(self, base: MobileBase, seam: Seam, wps: WPS, top_mm: float) -> dict:
        """비드를 홈 바닥까지 갈아낸다."""

    def now(self) -> float:
        """시뮬레이션 시각 [s]."""

    def stow(self, base: MobileBase, wps: WPS) -> None:
        """베이스가 움직이기 전에 팔을 접는다."""


REPAIR_HALF_M = 0.015             # 보수 범위: 결함 앞뒤로 이만큼
LAID_M = 0.005
TIGHT_MM = 1.0                                   # 마지막 층 앞에 이만큼도 안 남으면 레이저가 홈을 못 본다 → 그 전에 높이를 다시 잰다
SCAN_MM_S = 20.0                  # 아크를 끄고 틈을 재며 지나가는 속도
BEVEL_TOL_DEG = 1.0               # 처음 훑어 잰 개선각이 도면과 이보다 많이 다르면 잰 각으로 틈과 홈을 계산한다. shortcut: 시뮬레이션 측정 잡음(약 0.1도)으로 정한 값, 실물 레이저의 각 잡음을 재면 다시 정한다
GAP_M = 0.006                     # 한 바퀴 이음에서 비드 토막 사이가 이보다 벌어지면 용접이 안 된 자리로 본다 (가정값, 비드 반 폭쯤)


# --------------------------------------------------------------------------- 결과
@dataclass
class SegmentWeld:
    """한 구간에 지금 쌓여 있는 비드와, 그것을 만든 경로 오차 (s [m] 별)."""
    bead: Bead
    s: np.ndarray
    err_mm: np.ndarray
    info: dict
    wps: WPS | None = None            # 이 구간에 쓴 조건 (틈을 쟀으면 fill.plan 이 정한 것)
    laid: np.ndarray | None = None    # 실제로 쌓인 단면적 [mm²], LAID_M 간격

    @property
    def rms_mm(self) -> float:
        return float(np.sqrt(np.mean(self.err_mm ** 2)))


@dataclass
class SegmentResult:
    index: int
    base: str
    feasibility: list[str]
    inspection: InspectionResult | None = None
    repairs: int = 0
    bead: Bead | None = None
    info: dict = field(default_factory=dict)
    wps: WPS | None = None            # 실제로 쓴 조건


@dataclass
class WorkflowConfig:
    max_segment_m: float = 0.5        # 팔 도달범위 안에서 한 번에 용접할 길이
    standoff_m: float = 0.45
    max_repairs: int = 2
    dt: float = 0.05                  # 제어 주기 상한. 베이스의 control_dt 가 더 짧으면 그 값을 쓴다
    pqr_currents: tuple = (-20.0, 0.0, 20.0)       # WPS 기준값 대비 변화량
    pqr_speeds: tuple = (0.8, 1.0, 1.2)            # 배율
    qualify_rms_mm: float | None = None            # None 이면 WPS path_tol 사용
    seed: int = 0


class WeldWorkflow:
    def __init__(self, wps: WPS, seam: Seam, base: MobileBase, executor: Executor,
                 cfg: WorkflowConfig | None = None, record: WeldRecord | None = None,
                 site_error: np.ndarray | None = None, gap_at=None, melt_yield: float = 1.0, shrink_mm_kj: float = 0.0,
                 bevel_err_deg: float = 0.0):
        """seam: 계획(BIM) 용접선. site_error: 실제 = site_error @ 계획 (4x4), gap_at: 실제 루트 간격 (seam 의 위치 [m] → [mm], 없으면 0),
        melt_yield: 실제 용착 효율 (스패터로 잃고 남는 비율), shrink_mm_kj: 입열 1 kJ/mm 마다 틈이 좁아지는 양 [mm] (식으면서 두 판이 당겨진다),
        bevel_err_deg: 실제 개선각 − 도면 [도] (가스 절단 공차, BAM 실물 시편은 −3.3도). 모두 채점에만 쓰고 로봇에는 알려 주지 않는다 (가상 세계는 make_tracker 에 같은 값을 준다)."""
        self.gap_at, self.melt_yield, self.shrink, self.bevel_err = gap_at or (lambda s: 0.0), melt_yield, shrink_mm_kj, bevel_err_deg
        if world := getattr(getattr(executor, "tracker", None), "world", None):
            world.melt_yield = melt_yield
        self.site_error = np.eye(4) if site_error is None else site_error
        self.wps = wps
        self.seam = seam
        self.base = base
        self.exec = executor
        self.cfg = cfg or WorkflowConfig()
        self.rec = record or WeldRecord()
        self.rng = np.random.default_rng(self.cfg.seed)
        self.dt = min(self.cfg.dt, base.control_dt)
        if executor is not None:
            self.rec.clock = executor.now
        self.state = State.WPS_CHECK
        self.job: WPS | None = None       # 지금 구간의 실행 조건 (plan_fill)
        self.results: list[SegmentResult] = []

    # ---- 1. WPS ----
    def check_wps(self) -> bool:
        errs = self.wps.validate()
        self.rec.log("WPS_CHECK", wps_id=self.wps.wps_id, base_metal=self.wps.base_metal, position=self.wps.position,
                     ok=not errs, errors=errs, heat_input=self.wps.heat_input())
        return not errs

    # ---- 2. PQR: 조건 탐색 (쿠폰 시험 근사) ----
    def run_pqr(self) -> WPS | None:
        best, best_score = None, -np.inf
        tried = []
        for dI, k in itertools.product(self.cfg.pqr_currents, self.cfg.pqr_speeds):
            cand = replace(self.wps, current_a=self.wps.current_a + dI,
                           travel_speed_mm_s=self.wps.travel_speed_mm_s * k,
                           wire_feed_mm_s=self.wps.wire_feed_mm_s * (1 + dI / max(self.wps.current_a, 1)))
            if cand.validate():
                tried.append({"I": cand.current_a, "v": cand.travel_speed_mm_s, "ok": False})
                continue
            w, h = bead_cross_section(cand)
            # 점수: 입열량 범위 중앙에 가깝고, 비드 높이/폭이 적당하고, 빠를수록 좋음
            mid = (cand.heat_input_kj_mm.lo + cand.heat_input_kj_mm.hi) / 2
            span = cand.heat_input_kj_mm.hi - cand.heat_input_kj_mm.lo
            score = (-abs(cand.heat_input() - mid) / span
                     - abs(h / w - 0.3)
                     + 0.002 * cand.travel_speed_mm_s)
            tried.append({"I": cand.current_a, "v": cand.travel_speed_mm_s, "ok": True,
                          "HI": round(cand.heat_input(), 3), "w": round(w, 2), "h": round(h, 2),
                          "score": round(score, 4)})
            if score > best_score:
                best, best_score = cand, score
        self.rec.log("PQR", candidates=tried,
                     chosen=None if best is None else {"I": best.current_a, "v": best.travel_speed_mm_s})
        return best

    # ---- 3. 로봇 자격: 시험 용접선에서 경로 정확도 ----
    def qualify(self) -> bool:
        tol = self.cfg.qualify_rms_mm or self.wps.path_tol_mm
        test = self._segments()[0]
        if hard := blocking(self._move_base(test)):
            raise CannotStand(hard[0])
        times, poses = torch_trajectory(test, self.wps, self.dt)
        arc, info = self.exec.run(self.base, times, poses, self.wps, seam=test)
        err, along = self._path_error(arc, poses, test)
        rms = float(np.sqrt(np.mean(err ** 2)))
        ok = rms <= tol and info.get("ik_fail_ratio", 0) < 0.05
        self.rec.log("QUALIFY", ok=ok, rms_mm=rms, tol_mm=tol, along_mm=along, **info)
        return ok

    # ---- 4~6 ----
    def _segments(self) -> list[Seam]:
        L = self.seam.length
        n = max(1, int(np.ceil(L / self.cfg.max_segment_m)))
        cuts = np.linspace(0, L, n + 1)
        segs = []
        for a, b in zip(cuts[:-1], cuts[1:]):
            segs.append(self.seam.part(a, b))
        return segs

    def _move_base(self, seg: Seam) -> list[str]:
        self.exec.stow(self.base, self.wps)
        target = self.base.approach_pose(seg, self.cfg.standoff_m)
        path = self.base.move_to(target)
        issues = self.base.feasibility(seg)
        self.rec.log("MOVE_BASE", base=self.base.name, waypoints=len(path),
                     target=target[:3, 3].round(4).tolist(), issues=issues, unstuck=getattr(self.base, "unstuck", 0))
        return issues

    def _path_error(self, arc: np.ndarray, poses: np.ndarray, seg: Seam) -> tuple[np.ndarray, float]:
        """(용접선에 수직인 오차 [mm], 용접선 방향 평균 밀림 [mm]).

        합격 판정은 홈에서 벗어난 양, 즉 수직 성분으로 한다. 방향 밀림은 시작·끝 위치만 바꾸므로 따로 기록한다.
        휜 이음은 조금만 앞서거나 늦어도 접선이 달라진다 → 아크와 목표를 저마다 가장 가까운 홈 자리에서 (옆, 높이) 로 재어 견준다.
        밀림은 끝부분의 값이다: 모서리를 본 뒤에야 제자리를 알고 따라잡는다.
        """
        real, want = seg.transformed(self.site_error), seam_points_from_poses(self.site_error @ poses, self.wps)
        d = (arc - want) * 1000.0
        _, tan = real.sample(np.linspace(0, real.length, len(arc)))
        along = np.einsum("ij,ij->i", d, tan)
        if real.normals is None:
            return np.linalg.norm(d - along[:, None] * tan, axis=1), float(along.mean())
        across = []
        for P in (arc, want):
            q, lat, n = _nearest(real.whole or real, P)
            across.append(np.column_stack([np.einsum("ij,ij->i", P - q, v) for v in (lat, n)]) * 1000.0)
        return np.linalg.norm(across[0] - across[1], axis=1), float(along[-max(1, len(along) // 10):].mean())

    def plan_fill(self, i: int, seg: Seam) -> WPS:
        """아크를 끈 채 구간을 훑어 틈을 재고, 그 틈을 다 채울 패스 수와 속도를 정한다 (fill.plan). 틈을 재지 않는 WPS 면 그대로.

        용접선 센서가 없으면 틈을 도면값 0 으로 두고 measured=false 로 남긴다."""
        if self.wps.root_gap_mm is None or groove_of(self.wps) is None:
            return self.wps
        tracker, L = getattr(self.exec, "tracker", None), seg.length * 1000
        gap, wps, seen = [[0.0, L], [0.0, 0.0]], self.wps, None
        try:
            if tracker is not None:
                s, g, _ = self._scan(seg, self.wps)
                wps, g, seen = self._bevel(g)
                gap = fill.profile(s, g, L)
            job = fill.plan(wps, gap)
        except CannotFill as e:
            self.rec.log("CANNOT_FILL", segment=i, reason=str(e), s_mm=gap[0], gap_mm=gap[1], bevel_seen_deg=seen)
            raise
        self.job = job
        self.rec.log("FILL_PLAN", segment=i, measured=tracker is not None, **fill.summary(job), s_mm=gap[0], gap_mm=gap[1], bevel_seen_deg=seen, bevel_deg=job.bevel_deg)
        return job

    def _bevel(self, g: np.ndarray) -> tuple[WPS, np.ndarray, float | None]:
        """훑으며 두 벽의 기울기로 잰 개선각의 중앙값. 도면과 BEVEL_TOL_DEG 넘게 다르면 WPS 에 넣고 틈을 다시 센다:
        훑을 때는 도면 각으로 (윗면 폭 − 도면 폭) 을 틈으로 셌다 → 같은 윗면 폭이면 각이 작은 만큼 실제 틈이 넓다."""
        a = np.array(self.exec.tracker.angles, float)
        a = a[np.isfinite(a)]
        seen = round(float(np.median(a)), 2) if len(a) >= 20 else None
        drawn = groove_of(self.wps)
        if seen is None or abs(seen - drawn.angle_deg) <= BEVEL_TOL_DEG:
            return self.wps, g, seen
        real = replace(drawn, angle_deg=seen)
        return replace(self.wps, bevel_deg=seen), g + (drawn.width(drawn.depth_mm) - drawn.gap_mm) - (real.width(real.depth_mm) - real.gap_mm), seen

    def _scan(self, seg: Seam, wps: WPS, on: int = 0) -> np.ndarray:
        """아크를 끄고 구간을 훑는다. on: 이미 쌓은 패스 수. 반환: (용접선 위치 [mm], 루트 간격 [mm], 남은 깊이 [mm]) 의 세 줄."""
        scan = replace(wps, travel_speed_mm_s=SCAN_MM_S, weaving=replace(wps.weaving, pattern="none"))
        times, poses = torch_trajectory(seg, scan, self.dt, start_offset_mm=float(np.max(pass_levels(wps, on)[0])) if on else 0.0)
        self.exec.run(self.base, times, poses, scan, seam=seg, **({"on": on} if on else {}))
        return (np.array(self.exec.tracker.gaps) * [1000.0, 1.0, 1.0]).T

    def _early(self, wps: WPS, p: int, at: np.ndarray) -> bool:
        """틈이 좁아져서, 패스 p 를 계획대로 쌓으면 마지막 층 자리가 안 남는가."""
        a, b = pass_area(wps, p - 1, at)[0], pass_area(wps, p, at)[1]
        closed = self.exec.tracker.narrowed() * (b / a if p > 1 else 1.0)          # 지난 층에서 본 양은 그 아래까지 쌓았을 때의 것이다. 쌓는 양에 비례해 더 좁아진다
        g = groove_of(wps, at)
        g = replace(g, gap_mm=np.maximum(g.gap_mm - closed, 0.0))
        return bool(np.min(g.depth_mm - g.fill_level(b)) < TIGHT_MM)

    def _level(self, seg: Seam, wps: WPS, k0: int) -> WPS:
        """패스 k0 앞에서 채운 높이를 다시 재고, 남은 만큼에 맞춰 속도를 고친다 (fill.replan). 앞 층들에서 쌓인 오차가 여기서 지워진다."""
        s, _, deep = self._scan(seg, wps, k0)
        try:
            level = fill.profile(s[np.isfinite(deep)], wps.thickness_mm - deep[np.isfinite(deep)], seg.length * 1000)
            new = fill.replan(wps, level, k0, self.exec.tracker.narrowed())
        except CannotFill as e:
            self.rec.log("CANNOT_FILL", reason=str(e), after_passes=k0)
            raise
        want = np.asarray(pass_levels(wps, k0, np.array(level[0]))[0])
        self.rec.log("LEVEL", before_pass=k0, closed_mm=round(self.exec.tracker.closed, 2), s_mm=level[0], level_mm=level[1], planned_mm=np.broadcast_to(want, len(level[0])).round(2).tolist(),
                     passes=new.passes, speed_mm_s=fill.summary(new)["speed_mm_s"][k0:])
        return new

    def _weld(self, seg: Seam, wps: WPS, known: bool = False, start_mm: float = 0.0) -> SegmentWeld:
        """start_mm: seg 의 시작이 wps 를 정한 구간의 어느 위치인가 (일부만 다시 용접할 때)."""
        out = SegmentWeld(Bead(), np.zeros(0), np.zeros(0), {}, wps)
        sees = wps.gap_mm is not None and not known and getattr(getattr(getattr(self.exec, "tracker", None), "world", None), "sees_bead", False)
        if self.shrink:
            self.exec.tracker.world.closing = self.shrink * wps.heat_input() / wps.deposition_area_mm2()        # 송급이 일정해 입열과 쌓는 양은 비례한다
        at = np.arange(0.0, seg.length + LAID_M / 2, LAID_M) * 1000 + start_mm
        out.laid, p = np.zeros(len(at)), 0
        while p < wps.passes:
            if sees and p and wps.filled_mm is None and (p == wps.passes - 1 or self._early(wps, p, at)):
                out.wps = wps = self._level(seg, wps, p)
                self.job = wps
            a, b = pass_area(wps, p, at)
            out.laid += self.melt_yield * (b - a)
            # 다층: 이전 패스가 채운 높이에서 시작
            times, poses = torch_trajectory(seg, wps, self.dt, pass_index=p, start_mm=start_mm)
            arc, info = self.exec.run(self.base, times, poses, wps, arc_pass=p, seam=seg, known=known)
            err, info["along_mm"] = self._path_error(arc, poses, seg)
            b = build_bead(arc, wps, pass_index=p, dt=self.dt, start_mm=start_mm)
            inject_defects(b, wps, err, self.rng)
            out.bead.segments += b.segments
            out.bead.defects += b.defects
            out.s = np.concatenate([out.s, travel(seg.length, wps, self.dt, p, start_mm)[1]])
            out.err_mm = np.concatenate([out.err_mm, err])
            out.info[f"pass{p}"] = info
            self.rec.log("WELD", pass_index=p, length_mm=round(seg.length * 1000, 1), known=known,
                         rms_mm=float(np.sqrt(np.mean(err ** 2))), **info)
            p += 1
        return out

    def _inspect(self, seg: Seam, w: SegmentWeld) -> InspectionResult:
        """규칙 검사 + 한 바퀴 이음이면 비드가 안 덮인 자리. 앞 구간과 만나는 끝이 비면 이음이 끊긴 것이다 (판 이음의 끝은 잘라내는 부분이라 보지 않는다)."""
        wps = w.wps or self.wps
        res = inspect(w.bead, wps, w.err_mm, seam_length_m=seg.length)
        if wps.gap_mm is not None:
            self._check_fill(seg, w, wps, res)
        if seg.whole is None or not seg.whole.ring:
            return res
        real, L = seg.transformed(self.site_error), seg.length
        for p in range(wps.passes):
            s = np.sort([0.0, L, *(np.clip(seam_frame(real, x.center)[0], 0, L) for x in w.bead.segments if x.pass_index == p)])
            for a, b in zip(s[:-1], s[1:]):
                if b - a > GAP_M:
                    res.passed = False
                    res.reasons.append(f"{p + 1}층 미용접 {(b - a) * 1000:.0f}mm (구간 {a * 1000:.0f}~{b * 1000:.0f}mm)")
                    res.repair_points += list(real.sample(np.linspace(a, b, 2 + int((b - a) / REPAIR_HALF_M)))[0])
        return res

    def _check_fill(self, seg: Seam, w: SegmentWeld, wps: WPS, res: InspectionResult) -> None:
        """쌓은 쇳물이 **실제** 틈의 홈을 다 채웠는가. shortcut: 자리만 알려 준다. 틈을 잘못 쟀다는 뜻이라 같은 계획으로 보수해도 또 불합격하고 사람에게 간다."""
        s = np.arange(len(w.laid)) * LAID_M
        s0 = seam_frame(self.seam, seg.points[0])[0] + w.info["pass0"]["along_mm"] / 1000        # 로봇이 이음 방향으로 밀려 섰으면 실제로 쌓은 곳도 그만큼 옆이다
        real = replace(groove_of(wps), angle_deg=groove_of(self.wps).angle_deg + self.bevel_err, gap_mm=np.array([float(self.gap_at(s0 + x)) for x in s]))
        if self.shrink:
            real = replace(real, gap_mm=np.maximum(real.gap_mm - self.shrink * wps.heat_input() / wps.deposition_area_mm2() * w.laid / self.melt_yield, 0.0))
        low = real.depth_mm - real.fill_level(w.laid)
        res.underfill_mm, res.cap_mm = round(float(low.max()), 3), round(float(-low.min()), 3)
        for bad, name in ((low > DEFAULT_ACCEPTANCE["underfill"], "덜 채움"), (-low > DEFAULT_ACCEPTANCE["excess_reinforcement"], "덧살 과다")):
            if bad.any():
                res.passed = False
                res.reasons.append(f"{name} {np.abs(low[bad]).max():.1f}mm (구간 {s[bad].min() * 1000:.0f}~{s[bad].max() * 1000:.0f}mm)")
                res.repair_points += list(seg.transformed(self.site_error).sample(s[bad] + w.info["pass0"]["along_mm"] / 1000)[0])

    def _repair_spans(self, seg: Seam, res: InspectionResult, along_m: float = 0.0) -> list[tuple[float, float]]:
        """갈아낼 범위 [m], 로봇이 아는 좌표로. 결함 위치를 모르는 불합격(경로 오차)은 구간 전체.

        along_m: 용접할 때 비드가 이음 방향으로 밀린 양. 같은 자리에 선 로봇이 보는 결함 자리에도 같은 밀림이 들어 있다."""
        real, L = seg.transformed(self.site_error), seg.length
        spans = []
        for s in sorted(seam_frame(real, p)[0] - along_m for p in res.repair_points):
            a = min(max(s - REPAIR_HALF_M, 0.0), max(L - 2 * REPAIR_HALF_M, 0.0))
            b = min(a + 2 * REPAIR_HALF_M, L)
            if spans and a <= spans[-1][1]:
                spans[-1] = (spans[-1][0], max(b, spans[-1][1]))
            else:
                spans.append((a, b))
        return spans or [(0.0, L)]

    def _repair(self, i: int, seg: Seam, w: SegmentWeld, res: InspectionResult) -> SegmentWeld:
        """결함 자리만 갈아내고 그 자리만 다시 용접한다."""
        real = seg.transformed(self.site_error)
        wps = w.wps or self.wps
        for a, b in self._repair_spans(seg, res, w.info["pass0"]["along_mm"] / 1000):
            part = seg.part(a, b)
            top = float(np.max(pass_levels(wps, wps.passes - 1, np.linspace(a, b, 5) * 1000)[1]))
            info = self.exec.grind(self.base, part, wps, top)
            self.rec.log("GRIND", segment=i, from_mm=round(a * 1000, 1), to_mm=round(b * 1000, 1), **info)
            new = self._weld(part, wps, known=True, start_mm=a * 1000)
            # 걷어낸 자리는 계획 범위가 아니라 실제로 다시 용접한 곳이다 (용접선 방향으로 밀려 있으면 둘이 다르다)
            done = [seam_frame(real, x.center)[0] for x in new.bead.segments]
            keep = lambda p: not min(done) - 0.001 <= seam_frame(real, p)[0] <= max(done) + 0.001     # noqa: E731
            out = (w.s < a) | (w.s > b)
            laid, grid = None if w.laid is None else w.laid.copy(), np.arange(0 if w.laid is None else len(w.laid)) * LAID_M
            if laid is not None:
                redone = (grid >= a) & (grid <= b)
                laid[redone] = np.interp(grid[redone], a + np.arange(len(new.laid)) * LAID_M, new.laid)
            w = SegmentWeld(Bead([x for x in w.bead.segments if keep(x.center)] + new.bead.segments,
                                 [x for x in w.bead.defects if keep(x.position)] + new.bead.defects),
                            np.concatenate([w.s[out], new.s + a]), np.concatenate([w.err_mm[out], new.err_mm]),
                            {**w.info, "repair": new.info}, w.wps, laid)
        return w

    def run(self) -> list[SegmentResult]:
        try:
            return self._run()
        except Exception as e:                                # 로봇이 넘어지는 등 예상 밖의 일: 까닭을 기록에 남기고 거기서 멈춘다
            self.state = State.ABORT
            self.rec.log("ABORT", reason=f"{type(e).__name__}: {e}")
            raise

    def _run(self) -> list[SegmentResult]:
        if not self.check_wps():
            self.state = State.ABORT
            return []
        self.state = State.PQR
        chosen = self.run_pqr()
        if chosen is None:
            self.state = State.ABORT
            self.rec.log("ABORT", reason="PQR 합격 조건 없음")
            return []
        self.wps = chosen
        if not np.allclose(self.site_error, np.eye(4)):
            self.rec.log("SITE", shift_mm=(self.site_error[:3, 3] * 1000).round(3).tolist(),
                         matrix=self.site_error.tolist())
        self.state = State.QUALIFY
        try:
            reason = None if self.qualify() else "로봇 경로 정확도 미달"
        except (SeamNotFound, CannotStand) as e:
            reason = str(e)
        if reason:
            self.state = State.ABORT
            self.rec.log("ABORT", reason=reason)
            return []

        for i, seg in enumerate(self._segments()):
            self.state = State.MOVE_BASE
            issues = self._move_base(seg)
            r = SegmentResult(i, self.base.name, issues)
            hard = blocking(issues)
            if hard:
                self.rec.log("SETTLE", segment=i, ok=False, issues=hard)
                r.info["skipped"] = True
                self.results.append(r)
                continue
            self.state = State.SETTLE
            self.rec.log("SETTLE", segment=i, ok=True)

            self.state = State.WELD
            try:
                w = self._weld(seg, self.plan_fill(i, seg))
            except CannotFill as e:
                r.info["cannot_fill"] = str(e)
                self.results.append(r)
                continue
            except SeamNotFound as e:                     # 추측으로 용접하지 않고 이 구간을 사람에게 넘긴다
                self.rec.log("SEAM_NOT_FOUND", segment=i, reason=str(e))
                r.info["seam_not_found"] = str(e)
                self.results.append(r)
                continue
            self.state = State.INSPECT
            res = self._inspect(seg, w)
            self._log_inspection("INSPECT", i, w, res)
            while not res.passed and r.repairs < self.cfg.max_repairs:
                self.state = State.REPAIR
                r.repairs += 1
                w = self._repair(i, seg, w, res)
                res = self._inspect(seg, w)
                self._log_inspection("REPAIR", i, w, res, attempt=r.repairs)
            r.inspection, r.bead, r.info, r.wps = res, w.bead, w.info, w.wps
            self.state = State.RECORD
            self.rec.log("RECORD", segment=i, final_pass=res.passed, repairs=r.repairs, length_mm=round(seg.length * 1000, 1))
            self.results.append(r)
        self.state = State.DONE
        return self.results

    def _log_inspection(self, step: str, i: int, w: SegmentWeld, res: InspectionResult, **kw):
        self.rec.log(step, segment=i, **kw, passed=res.passed, reasons=res.reasons, rms_mm=res.path_rms_mm,
                     max_mm=res.path_max_mm, underfill_mm=res.underfill_mm, cap_mm=res.cap_mm, defects=[{"kind": d.kind, "size_mm": round(d.size_mm, 2),
                                                       "position": d.position.round(5).tolist()} for d in w.bead.defects])
