"""Isaac Sim 없이 네 가지 구성을 한 번에 돌려보는 오프라인 데모.

    python run_offline.py              # 전부
    python run_offline.py --base spider --surface ceiling
    python run_offline.py --site-error-mm 50 --site-yaw-deg 1     # BIM 과 실제 홈이 어긋난 현장 (레이저로 보정)
    python run_offline.py --site-error-mm 50 --no-sensor          # 보정이 없으면 어떻게 되는지

같은 WPS·같은 워크플로우로, 베이스만 바꿔 경로 오차와 합격률을 비교한다.
"""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np

from weldsim.bases.base import frame
from weldsim.clearance import Column
from weldsim.bases import FixedBase, WheeledAMR, Quadruped, MagneticSpider, VacuumSpider
from weldsim.records import WeldRecord
from weldsim.robot import Q_HOME, load_chain
from weldsim.executor import KinematicExecutor
from weldsim.seam import Seam, column_seam, site_shift
from weldsim.sensor import make_tracker
from weldsim.workflow import WeldWorkflow, WorkflowConfig
from weldsim.surface import ShellSurface
from weldsim.wps import load_wps

ROOT = Path(__file__).parent


def make_seam(surface: str) -> Seam:
    if surface == "floor":     # 작업대 위 수평 판재, 아래보기(1G)
        return Seam(np.array([[-0.5, 0.0, 0.40], [0.5, 0.0, 0.40]]), [0, 0, 1])
    if surface == "wall":      # 수직 벽 (x=0 면, +x 를 향함), 수평 용접선 (2G)
        return Seam(np.array([[0.0, -0.5, 1.5], [0.0, 0.5, 1.5]]), [1, 0, 0])
    if surface == "ceiling":   # 천장 (z=3 면, 아래를 향함), 위보기 (4G)
        return Seam(np.array([[-0.5, 0.0, 3.0], [0.5, 0.0, 3.0]]), [0, 0, -1])
    if surface == "shell":     # 위로 좁아지는 고로 철피의 세로 이음, 수직 자세 (3G)
        return Seam(np.array([[SHELL.r0 + SHELL.slope * z, 0.0, z] for z in (1.2, 2.19)]), [1.0, 0, -SHELL.slope])
    if surface == "rack":      # 파이프랙 통로 바닥판의 맞댐 이음 (1G). 로봇개가 계단으로 올라가 한 칸 걸어간 곳
        return Seam(np.array([[RACK_BAY, -0.25, RACK_H], [RACK_BAY, 0.25, RACK_H]]), [0, 0, 1])
    if surface == "deck":      # 공장동 데크판의 맞댐 이음 줄 (1G). AMR 이 이 줄의 세 구간을 돈다
        return Seam(np.array([[x, 12.0, DECK_H] for x in (14.75, 21.25)]), [0, 0, 1])
    if surface == "column":    # 건물 철골 기둥(각형강관 □400×400×12)의 현장이음 (2G). AMR 이 기둥을 돌며 네 모서리에서 한 구간씩 잇는다
        return column_seam([0.0, 0.0, COLUMN_Z], COLUMN, COLUMN_R, 0.012)
    raise ValueError(surface)


COLUMN, COLUMN_R, COLUMN_Z = 0.400, 0.042, 0.90      # 변, 모서리 바깥 반지름(두께의 3.5배), 바닥에서 이음까지 [m]
RISER_M = 0.25                            # 기둥 작업에서 팔 밑에 끼우는 받침대 [m]. 없으면 팔꿈치가 AMR 덮개에 박힌다
DECK_H = 5.3                              # site/plant.py steel_hall 의 데크판 아랫면 높이 [m]
RACK_H, RACK_BAY = 5.75, 8.0              # site/plant.py pipe_rack 의 1층 통로 높이, 기둥 간격 [m]
SHELL = ShellSurface(np.zeros(2), 6.0, 0.0, -0.10)
POSITION = {"floor": "1G", "rack": "1G", "deck": "1G", "wall": "2G", "column": "2G", "shell": "3G", "ceiling": "4G"}


CONFIG = {"column": partial(WorkflowConfig, max_segment_m=0.40, standoff_m=0.34)}        # 네 조각, 조각마다 모서리 하나를 마주 보고 선다


LEAN = {"column": 8.0}                     # 레이저를 눕힌 각 [도]. 똑바로 세우면 모서리에서 60번 잇달아 놓치고, 4도부터 한 번도 안 놓친다


HOME = {"column": np.array([0.0, -0.9, -2.0, 0.0, -1.75, 0.0])}      # 이동할 때의 팔 자세. 보통 자세(Q_HOME)는 토치를 앞으로 내밀어 기둥에 박힌다


def make_base(name: str, rng, surface: str | None = None):
    if name == "fixed":
        return FixedBase(floor_z=0.30, rng=rng)
    if name == "amr":
        base = WheeledAMR(floor_z=DECK_H + 0.012 if surface == "deck" else 0.0, riser_m=RISER_M if surface == "column" else 0.0, rng=rng)
        if surface == "column":                                # 몸통 가운데는 기둥 가운데에서 80 cm 안으로 지나지 않는다 (앞 범퍼가 48 cm 앞)
            base.around = Column((0.0, 0.0), COLUMN, COLUMN_R, 0.80)
            base.pose = frame([2.0, 0.8, 0.0], [-1, 0, 0], [0, 0, 1])
        return base
    if name == "quadruped":
        return Quadruped(floor_z=RACK_H + 0.012, rng=rng)          # 통로 바닥판(두께 12 mm) 위에 선다
    if name == "spider":
        return MagneticSpider(rng=rng, surface=SHELL if surface == "shell" else None)
    if name == "vacuum":                                       # 9%Ni 탱크 벽
        return VacuumSpider(rng=rng, surface=SHELL if surface == "shell" else None)
    raise ValueError(name)


def random_site_error(seam: Seam, err_m: float, yaw_rad: float, rng) -> np.ndarray:
    """옆·법선 ±err, 면 안 회전 ±yaw 에서 고르게 뽑는다. 용접선 방향 오차는 넣지 않는다 (sensor.py 의 한계 참고)."""
    return site_shift(seam, *rng.uniform(-err_m, err_m, 2), rng.uniform(-yaw_rad, yaw_rad))


def uneven_gap(lo_mm: float, hi_mm: float, length_m: float, seed: int, ring: bool = False):
    """현장에서 맞춰 세운 두 판의 루트 간격: 이음을 따라 lo → hi 로 벌어지고 ±0.4 mm 안에서 완만하게 굽는다 (가정).

    ring: 한 바퀴 도는 이음. 맞은편에서 hi 가 되었다가 lo 로 돌아온다 (만나는 자리에서 틈이 이어진다)."""
    at, rng = np.linspace(0, length_m, max(3, round(length_m / 0.1) + 1)), np.random.default_rng(seed + 2000)
    bend = rng.uniform(-0.4, 0.4, len(at)) * (hi_mm > lo_mm)
    if ring:
        bend[-1] = bend[0]
    g = np.clip(np.interp(at, [0, length_m / 2, length_m], [lo_mm, hi_mm if ring else (lo_mm + hi_mm) / 2, lo_mm if ring else hi_mm]) + bend, 0, None)
    return lambda s: np.interp(s, at, g)


def run(base_name: str, surface: str, seed: int, log_dir: Path | None, sensor: bool = True,
        site_error_mm: float = 0.0, site_yaw_deg: float = 0.0, gap_mm: tuple[float, float] = (0.0, 0.0), melt_yield: float = 1.0, shrink_mm_kj: float = 0.0,
        bevel_err_deg: float = 0.0):
    """gap_mm: 실제 루트 간격 (이음 시작, 끝). melt_yield: 실제 용착 효율. shrink_mm_kj: 입열 1 kJ/mm 마다 틈이 좁아지는 양. bevel_err_deg: 실제 개선각 − 도면."""
    rng = np.random.default_rng(seed)
    wps = load_wps(ROOT / "config" / "wps" / f"{POSITION[surface]}.json")
    base = make_base(base_name, rng, surface)
    rec = WeldRecord(log_dir / f"{base_name}_{surface}.jsonl" if log_dir else None)
    seam = make_seam(surface)
    err = random_site_error(seam, site_error_mm / 1000, np.radians(site_yaw_deg), np.random.default_rng(seed + 1000))
    gap_at = uneven_gap(*gap_mm, seam.length, seed, seam.ring)
    tracker = make_tracker(seam.transformed(err), wps, rng, LEAN.get(surface, 0.0), gap_at, bevel_err_deg) if sensor else None
    wf = WeldWorkflow(wps, seam, base, KinematicExecutor(load_chain(), HOME.get(surface, Q_HOME), tracker),
                      CONFIG.get(surface, WorkflowConfig)(seed=seed), rec, site_error=err, gap_at=gap_at, melt_yield=melt_yield, shrink_mm_kj=shrink_mm_kj, bevel_err_deg=bevel_err_deg)
    results = wf.run()
    segs = [{
        "seg": r.index,
        "skipped": r.info.get("skipped", False),
        "issues": r.feasibility,
        "pass": None if r.inspection is None else r.inspection.passed,
        "rms_mm": None if r.inspection is None else round(r.inspection.path_rms_mm, 3),
        "max_mm": None if r.inspection is None else round(r.inspection.path_max_mm, 3),
        "repairs": r.repairs,
        "passes": sum(k.startswith("pass") for k in r.info),
        "underfill_mm": None if r.inspection is None else r.inspection.underfill_mm,
        **({"stop": stop} if (stop := r.info.get("cannot_fill") or r.info.get("seam_not_found")) else {}),
    } for r in results]
    q = next((e for e in rec.events if e["step"] == "QUALIFY"), {})
    return {"base": base_name, "surface": surface, "final_state": wf.state.name,
            "site_error_mm": (err[:3, 3] * 1000).round(1).tolist(),
            "chosen_I": wf.wps.current_a, "chosen_v": wf.wps.travel_speed_mm_s,
            "qualify_rms_mm": round(q.get("rms_mm", float("nan")), 3), "segments": segs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="all", choices=["all", "fixed", "amr", "quadruped", "spider", "vacuum"])
    ap.add_argument("--surface", default=None, choices=[None, *POSITION])
    ap.add_argument("--no-sensor", action="store_true", help="레이저 용접선 센서 끔")
    ap.add_argument("--site-error-mm", type=float, default=0.0, help="BIM 과 실제 홈의 옆·높이 오차 한계")
    ap.add_argument("--site-yaw-deg", type=float, default=0.0)
    ap.add_argument("--gap-mm", type=float, nargs=2, default=(0.0, 0.0), metavar=("시작", "끝"), help="실제 루트 간격")
    ap.add_argument("--melt-yield", type=float, default=1.0, help="실제 용착 효율 (스패터로 잃고 남는 비율)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-dir", default=None)
    a = ap.parse_args()
    log_dir = Path(a.log_dir) if a.log_dir else None
    if log_dir:
        log_dir.mkdir(parents=True, exist_ok=True)

    combos = []
    if a.base == "all":
        combos = [("fixed", "floor"), ("amr", "floor"), ("quadruped", "rack"),
                  ("spider", "wall"), ("spider", "shell"), ("spider", "ceiling")]
    else:
        combos = [(a.base, a.surface or {"spider": "wall", "vacuum": "wall", "quadruped": "rack"}.get(a.base, "floor"))]
    for b, s in combos:
        print(json.dumps(run(b, s, a.seed, log_dir, not a.no_sensor, a.site_error_mm, a.site_yaw_deg, a.gap_mm, a.melt_yield), ensure_ascii=False))


if __name__ == "__main__":
    main()
