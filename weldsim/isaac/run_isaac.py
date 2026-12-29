"""Isaac Sim 에서 워크플로우 실행.

    ~/isaacsim62_env/bin/python -m weldsim.isaac.run_isaac --base fixed --arm-usd assets/opti3.usd
    ~/isaacsim62_env/bin/python -m weldsim.isaac.run_isaac --base spider --surface shell --arm-usd assets/opti3.usd --segments 2 --walk-away
    ~/isaacsim62_env/bin/python -m weldsim.isaac.run_isaac --base quadruped --arm-usd assets/opti3.usd --walk-away
    ~/isaacsim62_env/bin/python -m weldsim.isaac.run_isaac --base amr --arm-usd assets/opti3.usd --segments 3
    ~/isaacsim62_env/bin/python -m weldsim.isaac.run_isaac --base vacuum --arm-usd assets/opti3.usd --segments 2     # 9%Ni 탱크 벽을 걷는 진공발

fixed 를 뺀 베이스는 이동까지 물리로 돈다.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="fixed", choices=["fixed", "amr", "quadruped", "spider", "vacuum"])
    ap.add_argument("--surface", default=None, choices=[None, "floor", "rack", "deck", "column", "wall", "shell", "ceiling"])
    ap.add_argument("--arm-usd", required=True, help="OPTi3 USD (URDF Importer 로 변환한 것)")
    ap.add_argument("--arm-root", default="/World/opti3", help="팔 아티큘레이션 루트 프림")
    ap.add_argument("--arm-root-body", default=None, help="팔 루트 링크 프림 (기본: 자동으로 찾음)")
    ap.add_argument("--urdf", default=None,
                    help="IK 용 URDF (기본: robot.py 의 URDF. USD 와 같은 로봇이어야 함)")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--no-sensor", action="store_true", help="레이저 용접선 센서 끔")
    ap.add_argument("--site-error-mm", type=float, default=0.0, help="BIM 과 실제 홈의 옆·높이 오차 한계")
    ap.add_argument("--site-yaw-deg", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seam-mm", type=float, default=500.0, help="한 구간 길이 (짧게 줄여 빨리 확인할 때)")
    ap.add_argument("--segments", type=int, default=1, help="용접할 구간 수 (스파이더: 이어서, AMR: 데크는 3 m 간격으로 최대 3, 기둥은 모서리 최대 4)")
    ap.add_argument("--walk-away", action="store_true", help="다 용접한 뒤 조금 더 이동한다")
    ap.add_argument("--guide", default="tracker", choices=["tracker", "policy"], help="용접 중 보정: 레이저 추적기(기본) / 학습 정책 base-v1 (로봇개만)")
    ap.add_argument("--eye", default="laser", choices=["laser", "net"], help="아크가 켜져 있을 때 홈 읽기: 레이저 센서 모형(기본) / 카메라 영상 + 신경망 (stripe.Eye)")
    ap.add_argument("--arc-level", type=float, default=2.0, help="--eye net 의 영상에 낄 아크 빛 세기 (0~3)")
    ap.add_argument("--tag", default="", help="테이크 파일 이름 끝에 붙일 말 (앞선 테이크를 덮어쓰지 않게)")
    ap.add_argument("--gap-mm", type=float, nargs=2, default=(0.0, 0.0), metavar=("시작", "끝"), help="실제 루트 간격 (기둥과 AMR 여러 구간은 아직 안 됨)")
    ap.add_argument("--melt-yield", type=float, default=1.0, help="실제 용착 효율 (스패터로 잃고 남는 비율). 화면의 비드는 계획한 양으로 그려진다")
    ap.add_argument("--no-fx", action="store_true", help="비드·아크·불꽃 표시 끔")
    a = ap.parse_args()

    from weldsim.isaac import app as simapp
    simapp.launch(a.headless)

    # --- 여기부터 omni/isaacsim import 가능 ---
    from weldsim.bases import dog_model
    from weldsim.isaac import scene
    from weldsim.isaac.arm_driver import IsaacArmExecutor, PhysxWorld
    from weldsim.executor import grinder_mount
    from weldsim.groove import groove_of
    from weldsim.isaac.bead_viz import draw_defects
    from weldsim.isaac.camera import FilmCamera
    from weldsim.isaac.weld_fx import WeldFX
    from weldsim.robot import Q_HOME, URDF, load_chain
    from weldsim.records import WeldRecord
    from weldsim.take import Take
    from weldsim.workflow import WeldWorkflow, WorkflowConfig
    from weldsim.wps import find_wps
    from weldsim.seam import Seam
    from weldsim.sensor import LaserLine, SeamTracker, seam_frame
    from run_offline import CONFIG, HOME, LEAN, POSITION, make_base, make_seam, random_site_error, uneven_gap       # 같은 시나리오 재사용

    legged = a.base in ("spider", "vacuum")
    moves = a.base != "fixed"                                                # 이동까지 물리로 도는 베이스
    surface = a.surface or {"spider": "wall", "vacuum": "wall", "quadruped": "rack", "amr": "deck"}.get(a.base, "floor")
    seam = make_seam(surface)
    wps = find_wps(ROOT / "config" / "wps", "9%Ni" if a.base == "vacuum" else "SM490", POSITION[surface])
    rng = np.random.default_rng(a.seed)
    site_error = random_site_error(seam, a.site_error_mm / 1000, np.radians(a.site_yaw_deg),
                                   np.random.default_rng(a.seed + 1000))
    real = seam.transformed(site_error)                        # 씬은 실제 위치로, 로봇의 계획은 BIM(seam)으로

    gap_at = None
    if any(a.gap_mm):
        if surface == "column" or (a.segments > 1 and not legged):
            ap.error("--gap-mm 은 기둥과, 떨어져 있는 여러 구간에는 쓸 수 없음")
        gap_at = uneven_gap(*a.gap_mm, a.seam_mm / 1000 * a.segments, a.seed)

    stow_path, jobs = None, None
    if a.base == "quadruped":
        from weldsim.isaac.dog import ARM_BODY, DOG, setup
        a.arm_root, root, arm_body, stow_path = ARM_BODY, DOG, ARM_BODY, dog_model.ARM_STOW_PATH
        cut = min(a.seam_mm / 1000, seam.length) / 2                  # 이음 한가운데에서 --seam-mm 만큼
        job = Seam(seam.sample(seam.length / 2 + np.linspace(-cut, cut, 10))[0], seam.surface_normal)
        real = job.transformed(site_error)
        stage, base = setup(seam, groove_of(wps), rng, site_error, make_base("quadruped", rng, surface), gap_at=gap_at and (lambda s: gap_at(s - (seam.length / 2 - cut))))
        look = job.points.mean(axis=0)
    elif legged:
        from weldsim.isaac.spider_check import ARM, setup
        a.arm_root = ARM
        length = min(a.seam_mm / 1000 * a.segments, seam.length)
        job = Seam(seam.sample(np.linspace(0, length, 2 + 8 * a.segments))[0], seam.surface_normal)
        stage, base, _, _ = setup(surface, rng, site_error, a.arm_usd, job, WorkflowConfig(max_segment_m=a.seam_mm / 1000 + 1e-3), a.base, wps, gap_at)
        root, arm_body = "/World/spider", base.arm_body
        look = seam.sample(np.array([a.seam_mm / 2000]))[0][0]
    elif a.base == "amr":
        from weldsim.isaac.amr import AMR, ARM, setup
        a.arm_root, root, job = ARM, AMR, seam
        cut = min(a.seam_mm / 1000, 0.5) / 2
        jobs = [seam.part(k * seam.length / 4, (k + 1) * seam.length / 4) for k in range(a.segments)] if surface == "column" else [Seam(seam.sample(s + np.linspace(-cut, cut, 10))[0], seam.surface_normal) for s in (0.25, 3.25, 6.25)[:a.segments]]
        stage, base = setup(jobs, groove_of(wps), rng, site_error, make_base("amr", rng, surface), arm_usd=a.arm_usd, home=HOME.get(surface, Q_HOME), gap_at=gap_at)
        arm_body = base.arm_body
        look = jobs[0].points.mean(axis=0)
    else:
        stage = simapp.new_stage_with_physics()
        scene.add_lights(stage)
        scene.add_ground(stage)
        scene.add_groove_plates(stage, "/World/plate", real, groove_of(wps), gap_at=gap_at)
        base = make_base(a.base, rng, surface)
        job = WeldWorkflow(wps, seam, base, None, WorkflowConfig(max_segment_m=a.seam_mm / 1000))._segments()[0]
        base.pose = base.approach_pose(job)                    # 첫 구간 앞에 미리 놓는다
        scene.add_robot_usd(stage, a.arm_root, a.arm_usd, base.arm_base(base.pose))
        root = arm_body = a.arm_root_body or scene.find_arm_root_body(stage, a.arm_root)
        scene.fix_arm_to_world(stage, a.arm_root, arm_body, base.arm_base(base.pose))
        look = job.points.mean(axis=0)
        simapp.play()
        simapp.step(10)
    if not a.headless:
        from isaacsim.core.rendering_manager import ViewportManager
        ViewportManager.set_camera_view("/OmniverseKit_Persp", eye=look + [-1.0, -1.2, 0.8], target=look)

    chain = load_chain(a.urdf or URDF)
    joint_names = [j.name for j in chain.active]
    if not a.no_sensor:
        scene.add_laser_sensor(stage, a.arm_root, LaserLine(lean_deg=LEAN.get(surface, 0.0)).mount(wps.ctwd_mm / 1000))
    slide = scene.add_grinder(stage, a.arm_root, grinder_mount(wps.ctwd_mm / 1000))
    gap_from = seam_frame(job, jobs[0].points[0])[0] if jobs else 0.0      # 틈은 첫 구간의 시작에서 재고, 워크플로우는 이음 줄의 시작에서 잰다
    job_gap = gap_at and (lambda s: gap_at(s - gap_from))
    tracker = None if a.no_sensor else SeamTracker(groove_of(wps), PhysxWorld(job.transformed(site_error), groove_of(wps), job_gap), LaserLine(lean_deg=LEAN.get(surface, 0.0), rng=rng))
    executor = IsaacArmExecutor(root if moves else a.arm_root, arm_body, chain, HOME.get(surface, Q_HOME), joint_names, tracker, stow_path)

    if a.eye == "net":
        from weldsim.stripe import Eye
        tracker.sensor = Eye(a.arc_level, rng=rng)
        executor.on_frame.append(tracker.sensor.watch)
    if a.guide == "policy":
        from weldsim.seam_policy import Guide
        executor.guide = Guide(tracker)

    # 실행마다 기록 파일을 따로 남긴다 (누적 통계와 테이크가 이 파일을 가리킨다)
    log = ROOT / "logs" / "runs" / f"{a.base}_{surface}_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    rec = WeldRecord(log)
    seg_m = a.seam_mm / 1000 if legged else job.length
    wf = WeldWorkflow(wps, job, base, executor, CONFIG[surface](seed=a.seed) if surface in CONFIG else WorkflowConfig(max_segment_m=seg_m + 1e-3, seed=a.seed), rec,
                      site_error=site_error, gap_at=job_gap, melt_yield=a.melt_yield)
    if jobs:
        wf._segments = lambda: jobs                             # 떨어져 있는 구간들을 차례로 돈다
    take = Take(tracker, legs=base.leg_joints if moves else None, grinder=lambda: executor.grinder_out)
    executor.on_frame.append(take.add)
    if moves:
        base.on_frame.append(lambda: executor.report(wf.wps))       # 이동하는 동안도 테이크·화면에 남긴다
    else:
        wf._move_base = lambda seg: base.feasibility(seg)           # 이미 배치함 → 이동 생략
    if not a.no_fx:
        fx = WeldFX(stage, wps, real)

        def show(*state):
            fx.wps = wf.job or wf.wps                       # 비드 크기는 지금 구간의 조건으로
            fx.update(*state, draw=not a.headless)
            slide(executor.grinder_out)
            if tracker is not None and not a.headless:
                fx.show_laser(tracker.last_profile)
        executor.on_frame.append(show)
    results = wf.run()
    if a.walk_away and moves:
        last = wf._segments()[-1]
        step = last.sample(np.array([last.length / 2]))[1][0] * 0.4 if legged else np.array([1.5, 0, 0])
        wf._move_base(last.transformed(_shift(step)))
    take_path = ROOT / "logs" / "takes" / f"{a.base}_{surface}{a.tag and '_' + a.tag}.npz"
    take.save(take_path, wf.job or wf.wps, job.transformed(site_error), gap_mm=list(a.gap_mm), melt_yield=a.melt_yield, seed=a.seed, gap_from_m=gap_from, jobs=[r.wps.to_dict() for r in results if r.wps], base=a.base, surface=surface, record=str(log.relative_to(ROOT)),
              site_error=site_error.tolist())
    print("테이크:", take_path)
    print("상태:", wf.state.name, "| 기록:", log)
    print("자격:", next((e for e in rec.events if e["step"] == "QUALIFY"), None))
    for r in results:
        if r.bead is not None:
            draw_defects(stage, r.bead, surface_normal=seam.surface_normal)
        print(r.index, "합격" if r.inspection and r.inspection.passed else "불합격",
              None if r.inspection is None else r.inspection.reasons,
              None if r.inspection is None else f"RMS {r.inspection.path_rms_mm:.3f} mm", r.info)

    if not a.no_fx:
        for b in fx.beads:
            b.refresh(simapp.sim_time())
    cam = FilmCamera(stage, (1280, 720))
    cam.look(look + seam.surface_normal * 0.7 + [-0.9, -1.0, 0.0], look, focal_mm=35)
    simapp.step(20)
    cam.save_png(ROOT / "logs" / f"isaac_{a.base}_{surface}.png")
    if not a.headless:
        while simapp.app().is_running():
            simapp.step()
    simapp.close()


def _shift(d) -> np.ndarray:
    T = np.eye(4)
    T[:3, 3] = d
    return T


if __name__ == "__main__":
    main()
