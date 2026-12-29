"""스파이더 흡착 시험 (물리). 시연영상 D3 의 근거 수치도 여기서 나온다.

    ~/isaacsim62_env/bin/python -m weldsim.isaac.spider_check --surface shell
    ~/isaacsim62_env/bin/python -m weldsim.isaac.spider_check --surface ceiling
    ~/isaacsim62_env/bin/python -m weldsim.isaac.spider_check --surface wall --base vacuum
    ~/isaacsim62_env/bin/python -m weldsim.isaac.spider_check --surface shell --miss 0.15 --trials 10 [--blind]      # 가끔 안 붙는 발로 걷기

  1) 네 발로 서기  2) 체중을 옮기고 한 발 떼기  3) 그 상태에서 자석을 약하게 줄여 가며 미끄러지거나 떨어지는 힘 찾기
정역학 예측(MagneticSpider.adhesion_check)과 나란히 logs/adhesion_<면>.jsonl 에 남긴다.
--film 을 주면 시험하는 물리를 그 자리에서 실제 속도로 찍는다 (renders/D3_<면>.mp4, 화면 값은 .frames.jsonl).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


ARM = "/World/spider/opti3"
CREEP_MM_S, LOST_MM_S = 1.0, 10.0            # 밀리기 시작 / 놓침으로 보는 발 속도


def setup(surface: str, rng, site_error=None, arm_usd=str(ROOT / "assets" / "opti3.usd"), seam=None, cfg=None, kind="spider", wps=None, gap_at=None):
    """판재 + 스파이더 + 팔. 반환: (stage, base(IsaacSpider), seam, wps). gap_at: 실제 루트 간격 (이음 위치 [m] → [mm]). 시뮬은 재생 중이고 네 발이 붙어 있다."""
    from run_offline import POSITION, make_base, make_seam
    from weldsim.groove import groove_of
    from weldsim.isaac import app as simapp, scene
    from weldsim.isaac.spider import IsaacSpider, build_spider, mount_arm
    from weldsim.robot import Q_HOME, load_chain
    from weldsim.workflow import WeldWorkflow, WorkflowConfig
    from weldsim.wps import load_wps

    wps = wps or load_wps(ROOT / "config" / "wps" / f"{POSITION[surface]}.json")
    seam = seam or make_seam(surface)
    model = make_base(kind, rng, surface)
    E = np.eye(4) if site_error is None else site_error
    stage = simapp.new_stage_with_physics()
    scene.add_lights(stage)
    scene.add_ground(stage)
    scene.add_groove_plates(stage, "/World/plate", seam, groove_of(wps), half_width=1.2, run_out=1.0,
                            surface=model.surface, T=E, gap_at=gap_at)

    # 처음은 사람이 실제 강판 위에 붙여 준다: BIM 자세를 현장 오차만큼 옮기고, 홈 바닥이 아니라 판 윗면에 선다
    first = WeldWorkflow(wps, seam, model, None, cfg or WorkflowConfig())._segments()[0]
    body = model.approach_pose(first)
    feet, n = model.legs.stand(body, model.surface_at(first))
    q = model.legs.ik(body, feet, n)
    top = np.eye(4)
    top[:3, 3] = groove_of(wps).depth_mm / 1000 * body[:3, 2]
    body = E @ top @ body
    build_spider(stage, "/World/spider", model.legs, body, q, model.body_mass_kg, model.friction, model.magnet_force_n, vacuum=kind == "vacuum")
    scene.add_robot_usd(stage, ARM, arm_usd, body @ model.mount_offset)
    arm_body = scene.find_arm_root_body(stage, ARM)
    names = [j.name for j in load_chain().active]
    mount_arm(stage, "/World/spider/trunk", ARM, arm_body, model.mount_offset, dict(zip(names, Q_HOME)))
    simapp.play()
    simapp.step(1)
    base = IsaacSpider(stage, model, "/World/spider", body)
    base.arm_body = arm_body
    base.command(q)
    simapp.step(60)
    return stage, base, seam, wps


def walk_trials(surface: str, miss: float, trials: int, blind: bool):
    """디딘 발이 miss 의 확률로 제대로 안 붙을 때 위로 0.42 m 갔다가 돌아온다. blind: 붙었는지 확인하지 않고 다음 발을 뗀다.

    몸통이 면에서 10 cm 넘게 뜨거나 명령한 자리에서 10 cm 넘게 벗어나면 떨어진 것으로 보고 멈춘다. logs/adhesion_walk.jsonl 에 이어 쓴다."""
    from weldsim.bases.base import frame
    from weldsim.isaac import app as simapp
    from weldsim.records import WeldRecord
    rec = WeldRecord(ROOT / "logs" / "adhesion_walk.jsonl")
    for k in range(trials):
        simapp.before_step.clear()
        _, base, seam, _ = setup(surface, np.random.default_rng(k))
        base.rng = np.random.default_rng(k)
        base.model.miss_rate, base.model.check_grip = miss, not blind
        home, surf, off = base.cmd.copy(), base.model.surface_at(seam), []
        p, n = surf.project(home[:3, 3] + 0.42 * home[:3, 1])
        away = frame(p + base.model.body_offset_m * n, home[:3, 0], n)

        def watch():
            b = base.true_pose(0.0)[:3, 3]
            h, m = surf.project(b)
            off.append(abs(float(np.dot(b - h, m)) - base.model.body_offset_m))
            if off[-1] > 0.10 or not np.isfinite(off[-1]):
                raise RuntimeError("떨어짐")
        base.on_frame.append(watch)
        t0, end = simapp.sim_time(), "완주"
        try:
            base.move_to(away)
            base.move_to(home)
        except (RuntimeError, ValueError) as e:
            end = str(e)
        rec.log("WALK", surface=surface, seed=k, miss_rate=miss, checks_grip=not blind, end=end, misses=int(base.misses), retries=len(base.retries),
                sim_s=round(simapp.sim_time() - t0, 1), off_mm=round(1000 * max(off), 1), need_n=base.model.magnet_force_n, rated_n=base.model.rated_n)
        print("OK", rec.events[-1], flush=True)


def film(stage, base, surface: str):
    """매 프레임 물리 화면을 30 fps 로 받아 적는다. 반환: (화면 글자를 바꾸는 say, 끝내는 close)."""
    from pxr import Gf, UsdLux
    from weldsim import hud
    from weldsim.isaac import app as simapp
    from weldsim.isaac.camera import FilmCamera, VideoWriter
    from weldsim.isaac.shots import render_mode
    cam, m, out = FilmCamera(stage), base.true_pose(0), ROOT / "renders"
    up = -0.75 if surface == "ceiling" else 0.35
    cam.look(m[:3, 3] + 1.75 * m[:3, 2] + 1.05 * m[:3, 0] + 0.95 * m[:3, 1] + [0, 0, up], m[:3, 3] + 0.10 * m[:3, 2], focal_mm=32)
    fill = UsdLux.DomeLight.Define(stage, "/World/fill")
    fill.CreateIntensityAttr(260.0); fill.CreateColorAttr(Gf.Vec3f(0.62, 0.72, 1.0))
    render_mode(0)
    simapp.step(20)                                              # 노출과 그림이 자리 잡을 때까지
    video, log = VideoWriter(out / f"D3_{surface}.mp4", cam.res), (out / f"D3_{surface}.frames.jsonl").open("w", encoding="utf-8")
    now = {"state": "move", "title": "", "detail": lambda: {}}
    n = [0]

    def grab():
        n[0] += 1
        img = cam.frame()
        if n[0] % 2 or img is None or not now["title"]:
            return
        v = {"magnet_n": round(float(base._f[base.on].mean())), **now["detail"]()}
        names = {"magnet_n": "자석 {} N/발", "drift_mm": "붙은 발 미끄러짐 {:.2f} mm", "gap_mm": "든 발 높이 {:.0f} mm"}
        text = " · ".join(names[k].format(x) for k, x in v.items())
        head = f"물리 실시간 촬영 · {'천장' if surface == 'ceiling' else '벽'} · 시뮬 {simapp.sim_time():.1f} s"
        video.add(hud.draw(img, {"state": now["state"], "title": now["title"], "detail": text}, head))
        log.write(json.dumps({"frame": video.frames - 1, "sim_t": round(simapp.sim_time(), 3), "title": now["title"], **v}, ensure_ascii=False) + "\n")
    simapp.before_step.append(grab)

    def say(state, title, detail=lambda: {}):
        now.update(state=state, title=title, detail=detail)

    def close():
        simapp.before_step.remove(grab)
        video.close(); log.close()
        print("저장:", video.path, video.frames, "프레임", flush=True)
    return say, close


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="spider", choices=["spider", "vacuum"])
    ap.add_argument("--surface", default="shell", choices=["wall", "shell", "ceiling"])
    ap.add_argument("--film", action="store_true", help="시험 장면을 찍는다 (renders/D3_<면>.mp4)")
    ap.add_argument("--miss", type=float, help="걷기 시험: 디딘 발이 제대로 안 붙을 확률")
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--blind", action="store_true", help="걷기 시험: 붙었는지 확인하지 않는다 (비교용)")
    a = ap.parse_args()
    from weldsim.isaac import app as simapp
    simapp.launch(True)
    if a.miss is not None:
        walk_trials(a.surface, a.miss, a.trials, a.blind)
        return simapp.close()
    from weldsim.bases.spider_legs import CrawlGait
    from weldsim.isaac.camera import FilmCamera
    from weldsim.records import WeldRecord
    stage, base, seam, _ = setup(a.surface, np.random.default_rng(0), kind=a.base)
    name = a.surface if a.base == "spider" else f"{a.base}_{a.surface}"
    log = ROOT / "logs" / f"adhesion_{name}.jsonl"
    log.unlink(missing_ok=True)
    rec = WeldRecord(log)
    model = base.model
    surf = model.surface_at(seam)

    def soles():
        return np.array([base.sole(i)[0] for i in range(4)])

    def drift(p0, on, t):
        """t 초 동안 붙은 발이 움직인 가장 큰 거리 [mm]."""
        simapp.step(round(t / simapp.FRAME_DT))
        return float(np.linalg.norm(soles() - p0, axis=1)[on].max() * 1000)

    def predict(on):
        p = soles()
        n = np.array([surf.project(x)[1] for x in p])
        return model.adhesion_check(base.true_pose(0), p[on], n[on])

    def slip(p0, on):
        return lambda: {"drift_mm": float(np.linalg.norm(soles() - p0, axis=1)[on].max() * 1000)}
    say, cut = film(stage, base, a.surface) if a.film else (lambda *_: None, lambda: None)

    four = np.ones(4, bool)
    say("ok", "네 발로 서 있기", slip(soles(), four))
    gaps = [base.foot_gap(i) * 1000 for i in range(4)]
    d4 = drift(soles(), four, 3.0)
    rec.log("STAND", surface=a.surface, feet=4, drift_mm=d4, gaps_mm=gaps, sag_mm=float(np.linalg.norm(base.true_pose(0)[:3, 3] - base.cmd[:3, 3]) * 1000),
            magnet_n=base._f.round(1).tolist(), predicted=predict(four))
    print("OK 네 발", rec.events[-1], flush=True)

    # 한 발 떼기: 게이트의 첫 걸음만 실행하고 발이 가장 높이 떴을 때 멈춘다
    gait = CrawlGait(base.legs, surf, model.body_offset_m, base.cmd, feet=soles(), dt=simapp.FRAME_DT)
    goal = base.cmd.copy()
    goal[:3, 3] += base.cmd[:3, 1] * 0.14
    n_up = 0
    say("move", "체중을 옮기고 한 발 떼기")
    for _, _, on in gait.walk(goal, base._contact):
        base.on[:] = on
        base.command(gait.joints())
        simapp.step()
        n_up += not on.all()
        if n_up > 0.3 / simapp.FRAME_DT:
            break
    three = base.on.copy()
    up, p3 = int(np.argmin(three)), soles()
    say("ok", "한 발 뗀 채 5초 버티기", lambda: {**slip(p3, three)(), "gap_mm": float(base.foot_gap(up) * 1000)})
    d3 = drift(soles(), three, 5.0)
    rec.log("ONE_FOOT_UP", surface=a.surface, feet=int(three.sum()), seconds=5.0, drift_mm=d3,
            lifted_gap_mm=base.foot_gap(int(np.argmin(three))) * 1000, predicted=predict(three))
    print("OK 한 발 뗌", rec.events[-1], flush=True)
    if not a.film:
        cam = FilmCamera(stage, (1280, 720))
        mid = base.true_pose(0)
        cam.look(mid[:3, 3] + mid[:3, 2] * 1.3 + mid[:3, 0] * 0.9 + mid[:3, 1] * 0.8 + [0, 0, 0.3 if a.surface != "ceiling" else -0.4], mid[:3, 3], focal_mm=32)
        simapp.step(8)
        cam.save_png(ROOT / "logs" / f"adhesion_{name}.png")

    # 자석을 줄여 가며 밀리기 시작하는 힘과 놓치는 힘을 찾는다
    p = predict(three)
    margin = min(p["pull_margin"], p["slip_margin"]) * model.safety_factor         # 안전율을 뺀 순수 배율
    f0, creep = model.magnet_force_n, None
    p4 = soles()
    say("grind", "자석을 조금씩 약하게", slip(p4, three))
    for f in np.arange(1.0, 0.0, -0.04) * f0:
        if model.rise_s:
            model.magnet_force_n = float(f)
        else:
            model.rated_n *= f / model.hold(0.0)                  # 틈 없이 디뎠을 때 f 가 나오는 자석. 휜 면에서는 그보다 약하다
        simapp.step(20)
        p0 = soles()
        d = drift(p0, three, 1.0)
        per = np.linalg.norm(soles() - p0, axis=1) * 1000
        print(f"OK 자석 {f:.0f} N: 1초 동안 발별 이동 {per.round(3).tolist()} mm, 틈 {[round(base.foot_gap(i) * 1000, 2) for i in range(4)]}", flush=True)
        if d > CREEP_MM_S and creep is None:
            creep = float(f)
            say("bad", "미끄러지기 시작", slip(p4, three))
        if d > LOST_MM_S:
            rec.log("LOST_GRIP", surface=a.surface, magnet_n=float(base._f[three].mean()), flat_n=float(f), creep_from_n=creep, drift_mm_per_s=d,
                    statics_predicts_n=f0 / margin)
            if a.film:
                say("bad", "놓침", slip(p4, three))
                simapp.step(45)
            break
    cut()
    print("OK 놓친 힘", rec.events[-1], flush=True)
    simapp.close()


if __name__ == "__main__":
    main()
