"""컷 렌더: 테이크(실행 기록)를 다시 그려 renders/ 에 저장한다.

    ~/isaacsim62_env/bin/python -m weldsim.isaac.shots phase1_closeup --take logs/takes/fixed_floor.npz
    ... --still 4.0          # 컷 안의 그 시각 PNG 한 장만 (조명·구도 확인용)

로봇 동작·비드·수치는 테이크와 기록(jsonl)에 있는 그대로 쓴다. 여기서 정하는 것은 조명, 카메라, 배속뿐이다.
글자가 없는 <컷>.mp4 와 기록 수치를 얹은 <컷>_hud.mp4 를 같이 만든다.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

FPS = 30


def render_mode(spp: int, bloom: float = 0.01):
    """spp=0: 실시간 레이트레이싱, 그 외: 패스 트레이싱 (프레임당 표본 수)."""
    import carb
    s = carb.settings.get_settings()
    s.set("/rtx/post/histogram/enabled", False)                 # 자동 노출 끔: 아크가 깜빡일 때 배경이 출렁이지 않게
    s.set("/rtx/post/lensFlares/enabled", bloom > 0)            # 번짐(블룸)
    s.set("/rtx/post/lensFlares/flareScale", float(bloom))
    s.set("/rtx/post/tonemap/op", 6)                            # ACES: 밝은 곳이 흰색으로 천천히 넘어간다
    if spp:
        s.set("/rtx/rendermode", "PathTracing")
        s.set("/rtx/pathtracing/spp", min(spp, 32))
        s.set("/rtx/pathtracing/totalSpp", spp)
        s.set("/rtx/pathtracing/maxBounces", 5)
        s.set("/rtx/pathtracing/cached/enabled", False)         # 간접광 캐시: 장면을 읽는 동안의 빛이 남아 실행마다 밝기가 달라진다
        s.set("/rtx/pathtracing/optixDenoiser/enabled", True)


def capture(subframes: int):
    import omni.replicator.core as rep
    rep.orchestrator.step(rt_subframes=subframes, delta_time=0.0, pause_timeline=True)


@dataclass
class Shot:
    fx: object                     # WeldFX
    cuts: list                     # [(시작, 끝, 배속)] 테이크 시각 [s]
    camera: object                 # camera(cam, u, t): u = 컷 진행 0→1, t = 테이크 시각
    header: str = ""               # HUD 첫 줄
    line: object = None            # line(시각) → 화면 글자. 없으면 기록의 작업 상태 (hud.lines_at)
    overlay: object = None         # overlay(그림, 카메라, 시각) → 그림. 글자가 있는 영상에만 그린다
    bloom: float = 0.0             # 번짐. 0 이면 --bloom 값
    haze: tuple = (0.55, 0.62, 0.70)      # 하늘빛을 받은 용접 연기의 밝기 (AMR 컷)
    views: tuple = ()              # 나눈 화면: 함수마다 장면을 바꿔 한 번씩 그리고 나란히 붙인다

    def times(self) -> np.ndarray:
        """프레임마다의 테이크 시각."""
        return np.concatenate([np.arange(a, b, k / FPS) for a, b, k in self.cuts])

    def speed(self, t: float) -> float:
        return next((k for a, b, k in self.cuts if a <= t < b), 1.0)


def puppet(stage, base: str, arm_usd: str, root: str = "/World", surface: str = "deck"):
    """테이크의 로봇. 반환: (pose(take, 프레임 번호), 팔이 들어 있는 프림 경로). root: 벽 로봇을 두 대 놓을 때 (K-S8)."""
    from weldsim.isaac import scene
    from weldsim.robot import load_chain
    if base == "quadruped":                                     # 팔까지 한 USD
        from weldsim.bases import Quadruped
        from weldsim.isaac.dog import DOG, DogPuppet
        dog, to_body = DogPuppet(stage), np.linalg.inv(Quadruped().mount_offset)
        return (lambda k, i: dog.pose(k["legs"][i], k["q"][i], k["base"][i] @ to_body)), DOG
    arm = scene.RobotPuppet(stage, f"{root}/opti3", arm_usd, load_chain())
    if base == "fixed":
        return (lambda k, i: arm.pose(k["q"][i], k["base"][i])), "/World/opti3"
    if base == "amr":
        from run_offline import make_base
        from weldsim.isaac.amr import AmrPuppet
        model = make_base("amr", None, surface)
        amr, to_amr = AmrPuppet(stage, model.riser_m), np.linalg.inv(model.mount_offset)

        def drive(k, i):
            arm.pose(k["q"][i], k["base"][i])
            amr.pose(k["legs"][i], k["base"][i] @ to_amr)
        return drive, "/World/opti3"
    from weldsim.bases import MagneticSpider, VacuumSpider
    from weldsim.isaac.spider import SpiderPuppet
    model = VacuumSpider() if base == "vacuum" else MagneticSpider()
    spider, to_spider = SpiderPuppet(stage, f"{root}/spider", model.legs, base == "vacuum"), np.linalg.inv(model.mount_offset)

    def pose(k, i):
        arm.pose(k["q"][i], k["base"][i])
        spider.pose(k["legs"][i], k["base"][i] @ to_spider)
    return pose, f"{root}/opti3"


def phase1_closeup(stage, take, a):
    """고정 OPTi3 토치 근접. 첫 패스에서 비드가 어느 정도 자란 뒤 10초."""
    from pxr import Gf, UsdGeom, UsdLux
    from weldsim.groove import groove_of
    from weldsim.isaac import scene
    from weldsim.isaac.weld_fx import WeldFX
    wps, seam = take["wps"], take["seam"]
    sky = UsdLux.DomeLight.Define(stage, "/World/sky")
    sky.CreateIntensityAttr(120.0)
    sky.CreateColorAttr(Gf.Vec3f(0.55, 0.68, 1.0))
    key = UsdLux.RectLight.Define(stage, "/World/key")
    key.CreateWidthAttr(0.6); key.CreateHeightAttr(0.3); key.CreateIntensityAttr(9000.0)
    key.CreateColorAttr(Gf.Vec3f(1.0, 0.86, 0.70))
    UsdGeom.XformCommonAPI(key).SetTranslate(Gf.Vec3d(-0.9, 0.7, 1.5))
    UsdGeom.XformCommonAPI(key).SetRotate(Gf.Vec3f(-30, -35, 0))
    g = scene.add_ground(stage, size=12.0)
    scene.bind(g.GetPrim(), scene.pbr_material(stage, "/World/floor_mat", (0.10, 0.10, 0.11), 0.0, 0.5))
    scene.add_groove_plates(stage, "/World/plate", seam, groove_of(wps))
    fx = WeldFX(stage, wps, seam)

    first = int(np.argmax(take["arc_pass"] == 0))
    t0 = take["t"][first] + 18.0                                # 뒤에 식은 비드가 7 cm 남짓 생긴 시점
    tan = np.diff(seam.points[:2], axis=0)[0]
    tan /= np.linalg.norm(tan)
    side = np.cross(seam.surface_normal, tan)
    p0 = take["arc"][np.searchsorted(take["t"], t0)]

    def camera(cam, u, t):
        """비드 뒤쪽에서 천천히 따라가며 조금 다가간다."""
        c = p0 + tan * (u * 10.0 * wps.travel_speed_mm_s / 1000 - 0.012)
        dist = 0.25 - 0.05 * u
        eye = c + dist * (-0.50 * tan - 0.42 * side + 0.76 * seam.surface_normal)
        cam.look(eye, c, focal_mm=70, fstop=a.fstop)
    return Shot(fx, [(t0, t0 + 10.0, 1.0)], camera, "고정 OPTi3 · 1G")


def furnace(stage, take, sky=(240.0, (0.50, 0.64, 1.0)), sun=(1900.0, (1.0, 0.74, 0.52), (0.35, 1.0, 0.42))):
    """고로 철피 셀: 용접 중인 두 패널(실제 홈 있음) + 나머지 철피·작업발판·지면. 해 질 녘."""
    from pxr import Gf, UsdLux
    from run_offline import SHELL, make_seam
    from weldsim.groove import groove_of
    from weldsim.isaac import scene
    from weldsim.site.builder import Site
    from weldsim.site.plant import ring_platform, shell_stack
    from weldsim.site.usd import write
    d = UsdLux.DomeLight.Define(stage, "/World/sky")
    d.CreateIntensityAttr(sky[0]); d.CreateColorAttr(Gf.Vec3f(*sky[1]))
    s = UsdLux.DistantLight.Define(stage, "/World/sun")
    s.CreateIntensityAttr(sun[0]); s.CreateColorAttr(Gf.Vec3f(*sun[1])); s.CreateAngleAttr(0.8)
    scene.aim_light(s, sun[2])
    g = scene.add_ground(stage, size=400.0)
    scene.bind(g.GetPrim(), scene.pbr_material(stage, "/World/floor_mat", (0.13, 0.12, 0.11), 0.0, 0.9))

    groove, n = groove_of(take["wps"]), 12
    T = np.array(take["meta"]["site_error"])
    half = np.pi * SHELL.r0 / n * 0.965
    scene.add_groove_plates(stage, "/World/plate", make_seam("shell"), groove, half_width=half, run_out=1.0, surface=SHELL, T=T, look="shell")
    r = lambda z: SHELL.r0 + SHELL.slope * z + groove.depth_mm / 1000                                  # noqa: E731
    z = [0.2 + 2.985 * k for k in range(5)]
    cell = Site(0)
    shell_stack(cell, (0, 0), [(a, b, r(a), r(b)) for a, b in zip(z, z[1:])], n, 0.05, "shell", 0.0, 0.9, "cell", "BF")
    cell.panels = [p for p in cell.panels if p["name"] not in ("BF_c0_p0", f"BF_c0_p{n - 1}")]
    for zz in (4.6, 9.0):
        ring_platform(cell, (0, 0), zz, r(zz) + 0.15, 1.1, 0.0)
    cell.rod((0, 0, 0), (0, 0, 0.2), r(0) + 0.6, "concrete", 0.0)
    write(stage, cell.at(1.0), "/World/cell")
    scene._xform_from_matrix(stage.GetPrimAtPath("/World/cell"), T)



def K_S4(stage, take, a):
    """스파이더 근접: 결함 표시 → 그라인딩 → 재용접 → 합격."""
    from weldsim.executor import GRIND
    from weldsim.isaac.weld_fx import WeldFX
    furnace(stage, take)
    t, k, seam = take["t"], take["arc_pass"], take["seam"]
    fx = WeldFX(stage, take["wps"], seam)
    ev = take["events"]
    fail = next(e for e in ev if e["step"] == "INSPECT" and not e["passed"])
    good = next(e for e in ev if e["step"] == "REPAIR" and e["passed"] and e["sim_t"] > fail["sim_t"])
    cut = t[(k == GRIND) & (t > fail["sim_t"]) & (t < good["sim_t"])]
    weld = t[(k >= 0) & (t > cut[-1]) & (t < good["sim_t"])]
    p = np.array(fail["defects"][0]["position"])
    n = seam.surface_normal
    up = np.array([0, 0, 1.0])
    out = np.cross(up, n)                                        # 스파이더 반대쪽 (용접선에서 본 옆)

    def camera(cam, u, _):
        e = u * u * (3 - 2 * u)
        eye = p + n * (0.80 - 0.16 * e) + out * (0.62 - 0.12 * e) + up * (0.34 - 0.16 * e)
        cam.look(eye, p + n * 0.10 - out * (0.20 - 0.08 * e) + up * 0.03, focal_mm=30 + 8 * e, fstop=a.fstop)
    return Shot(fx, [(fail["sim_t"] - 0.3, fail["sim_t"] + 1.0, 1.0), (cut[0] - 0.4, cut[-1] + 0.2, 3.5),
                     (weld[0] - 0.2, good["sim_t"], 6.0), (good["sim_t"], good["sim_t"] + 1.5, 1.0)], camera, "철피 세로 이음 · 3G · 자석발 스파이더")


class _TakeArc:
    """불티(night.Shower)에게 주는 아크 하나: 켜짐·꺼짐은 테이크 그대로."""
    n = 1

    def __init__(self, take):
        self.t, self.on = take["t"], take["arc_pass"] >= 0

    def lit(self, t, _):
        return self.on[np.clip(np.searchsorted(self.t, t, side="right") - 1, 0, len(self.t) - 1)]


def H_R1(stage, take, a):
    """대표 장면 (밤): 철피에 매달린 스파이더 위의 OPTi3 를 아래에서 올려다본다. 동작·비드·수치는 테이크 그대로, 조명·안개·불티는 무대 장치."""
    from weldsim.isaac import night
    from weldsim.isaac.weld_fx import WeldFX
    furnace(stage, take, sky=(26.0, (0.42, 0.58, 1.0)), sun=(0.0, (1, 1, 1), (0, 0, 1)))
    seam, n, up = take["seam"], take["seam"].surface_normal, np.array([0, 0, 1.0])
    fx = WeldFX(stage, take["wps"], seam)
    fx.arc_intensity *= 8.0                                      # 홈 속의 아크가 1.5 m 떨어진 밤 화면에서 하얗게 보이게 (보기용)
    fx.arc.GetRadiusAttr().Set(0.004)
    fx.lift = fx.top_mm / 1000 + 0.003
    out = np.cross(up, n)
    t0 = take["t"][np.argmax(take["arc_pass"] == 1)] + 12.0
    k0 = int(np.searchsorted(take["t"], t0))
    p, body = take["arc"][k0], take["base"][k0][:3, 3]
    night.lamp(stage, "/World/rim", p + 1.0 * n - 4.5 * out + 3.6 * up, night.WARM, 2.6e5, 0.25, body, 30.0)             # 뒤쪽 위: 윤곽
    night.lamp(stage, "/World/side", p + 3.4 * n + 2.6 * out + 2.4 * up, night.WHITE, 5.0e4, 0.35, body, 28.0)         # 앞쪽: 로봇 표면
    night.haze(30.0, height=30.0)
    shower = night.Shower(stage, _TakeArc(take), 1500, width_m=0.0011, floor_z=0.02)
    shower.SHUTTER, shower.speed = 1 / 90, 0.55 * shower.speed
    c = 0.45 * p + 0.55 * body

    def camera(cam, u, now):
        k = int(np.searchsorted(take["t"], now, side="right")) - 1
        shower.set([take["arc"][k] + 0.01 * n], [n], now)
        e = u * u * (3 - 2 * u)
        cam.look(c + (1.25 - 0.15 * e) * n + (0.95 - 0.30 * e) * out - (0.75 - 0.15 * e) * up, c + 0.05 * up, focal_mm=26, fstop=a.fstop)
    return Shot(fx, [(t0, t0 + 8.0, 1.0)], camera, "철피 세로 이음 · 3G · OPTi3 + 자석발 스파이더", bloom=0.05)


def H_R2(stage, take, a):
    """AMR 데크 (밤): 검사 AI 가 비드를 훑어 기공을 찾고 → 규칙이 불합격 → 갈아내고 다시 용접 두 번 → 다시 훑어 합격.

    AI 판독은 scripts/inspect_take.py 가 끝난 실행의 비드를 다시 본 결과 파일(logs/bead_check/<테이크>.*)이고, 합격·불합격은 실행 때의 규칙(inspection.py)이다."""
    from pxr import Gf, UsdGeom, UsdLux
    from run_offline import make_seam
    from weldsim import hud
    from weldsim.bead import pass_levels
    from weldsim.executor import GRIND
    from weldsim.groove import groove_of
    from weldsim.isaac import night, plant_view, scene
    from weldsim.isaac.amr import build_deck
    from weldsim.isaac.weld_fx import WeldFX
    d = UsdLux.DomeLight.Define(stage, "/World/sky")
    d.CreateIntensityAttr(45.0); d.CreateColorAttr(Gf.Vec3f(0.42, 0.58, 1.0))
    plant_view.ground(stage)
    wps, seam, ev, t, arc = take["wps"], take["seam"], take["events"], take["t"], take["arc_pass"]
    build_deck(stage, [make_seam("deck")], groove_of(wps), np.array(take["meta"]["site_error"]))
    fx = WeldFX(stage, wps, seam)
    fx.arc_intensity *= 8.0                                      # H-R1 과 같은 보기용 값
    fx.arc.GetRadiusAttr().Set(0.004)
    fx.lift = fx.top_mm / 1000 + 0.003
    shower = night.Shower(stage, _TakeArc(take), 1500, width_m=0.0011, floor_z=seam.points[0, 2] + groove_of(wps).depth_mm / 1000)
    shower.SHUTTER, shower.speed = 1 / 90, 0.55 * shower.speed

    # 기록: 불합격이 나고 마지막에 합격한 구간과 그 구간의 AI 판독
    fi, fail = next((i, e) for i, e in enumerate(ev) if e["step"] == "INSPECT" and not e["passed"])
    good = next(e for e in ev if e["step"] == "REPAIR" and e["passed"] and e["sim_t"] > fail["sim_t"])
    src = f"logs/bead_check/{Path(a.take).stem}.jsonl"
    ai, maps = hud.load_events(ROOT / src), np.load(ROOT / src.replace(".jsonl", ".npz"))
    scans = {k: next((i, e) for i, e in enumerate(ai) if e.get("key") == f"{fail['segment']}_{k}") for k in ("before", "after")}
    limit = ai[0]["limit_mm"]
    n, up_mm = seam.surface_normal, pass_levels(wps, wps.passes - 1)[1]
    tan = (seam.points[-1] - seam.points[0]) / seam.length
    side = np.cross(n, tan)
    at = lambda mm, y=0.0: seam.points[0] + np.multiply.outer(np.asarray(mm) / 1000, tan) + y * side + up_mm / 1000 * n          # noqa: E731
    pores = []
    for j, f in enumerate(fail["defects"]):                      # 기록된 자리·크기 그대로의 구멍. 그라인더가 닿으면 지운다
        ball = UsdGeom.Sphere.Define(stage, f"/World/pore{j}")
        ball.CreateRadiusAttr(f["size_mm"] / 2000)
        mm = float(np.dot(np.array(f["position"]) - seam.points[0], tan) * 1000)
        UsdGeom.XformCommonAPI(ball).SetTranslate(Gf.Vec3d(*map(float, at(mm))))
        scene.bind(ball.GetPrim(), scene.pbr_material(stage, "/World/pore_mat", (0.012, 0.011, 0.010), 0.0, 0.9))
        near = (arc == GRIND) & (t > fail["sim_t"]) & (np.linalg.norm(take["arc"] - f["position"], axis=1) < 0.004)
        pores.append((UsdGeom.Imageable(ball.GetPrim()), t[np.argmax(near)]))

    c = at((scans["before"][1]["from_mm"] + scans["before"][1]["to_mm"]) / 2)
    body = take["base"][np.searchsorted(t, fail["sim_t"])][:3, 3]
    night.lamp(stage, "/World/rim", c + 2.6 * side - 2.4 * tan + 2.2 * n, night.WARM, 1.6e5, 0.25, body, 34.0)        # 뒤쪽 위: 윤곽
    night.lamp(stage, "/World/key", c - 2.2 * side + 1.8 * tan + 1.9 * n, night.WHITE, 1.6e5, 0.30, c, 60.0)        # 앞쪽: 비드와 로봇 표면
    night.lamp(stage, "/World/graze", c - 1.1 * side + 1.3 * tan + 0.40 * n, night.WHITE, 5.0e4, 0.08, c, 60.0)      # 낮게 스치는 빛: 비드 물결과 기공
    night.haze(30.0, height=30.0)

    # 컷: 멈춘 화면에서 판독(6초) → 그라인딩·재용접 묶음들 → 합격 뒤 다시 판독
    t0, STILL = fail["sim_t"], 0.04
    cuts, work = [(t0, t0 + 6.0 * STILL, STILL)], (t > t0) & (t < good["sim_t"])
    for kind, speed in ((arc == GRIND, 3.5), (arc >= 0, 8.0)):
        i = np.flatnonzero(work & kind)
        for r in np.split(i, np.flatnonzero(np.diff(t[i]) > 5.0) + 1):          # 패스 사이(3.5초)는 잇고, 일 사이는 끊는다
            cuts.append((t[r[0]] - 0.2, t[r[-1]] + 0.2, speed))
    cuts = sorted(cuts) + [(good["sim_t"], good["sim_t"] + 3.5, 1.0)]

    def scanning(now):
        """(판독 이름, 훑은 비율 0~1, 다 훑고 물러난 비율 0~1) 또는 None."""
        if now < cuts[0][1]:
            s, scan_s = (now - t0) / STILL, 4.0
        elif now >= good["sim_t"]:
            s, scan_s = now - good["sim_t"], 1.8
        else:
            return None
        return "before" if now < cuts[0][1] else "after", min(s / scan_s, 1.0), float(np.clip((s - scan_s) / 0.9, 0, 1))

    def camera(cam, u, now):
        k = int(np.searchsorted(t, now, side="right")) - 1
        shower.set([take["arc"][k] + 0.008 * n], [n], now)
        for ball, gone in pores:
            ball.GetVisibilityAttr().Set("invisible" if now >= gone else "inherited")
        w = scanning(now)
        if w:
            e, (a0, a1) = w[2] * w[2] * (3 - 2 * w[2]), (scans["before"][1][m] for m in ("from_mm", "to_mm"))
            head = at(a0 + 15 + (a1 - a0 - 30) * w[1])                             # 읽는 자리를 따라가며 가까이, 다 읽으면 물러나 전체
            near, far = head - 0.075 * side - 0.085 * tan + 0.085 * n, c - 0.15 * side - 0.12 * tan + 0.17 * n
            cam.look((1 - e) * near + e * far, (1 - e) * head + e * (c + 0.01 * tan), focal_mm=30, fstop=a.fstop)
        else:
            e = (now - t0) / (good["sim_t"] - t0)
            cam.look(c - 0.62 * side - (0.46 - 0.30 * e) * tan + 0.20 * n, c + 0.10 * side + 0.10 * n, focal_mm=32, fstop=a.fstop)

    def text(now):
        w = scanning(now)
        if w is None or (w[0] == "before" and now > t0 + 5.2 * STILL) or (w[0] == "after" and now > good["sim_t"] + 2.4):
            return hud.lines_at(ev, now, int(arc[np.searchsorted(t, now, side="right") - 1]))       # 규칙의 판정과 작업 상태
        i, e = scans[w[0]]
        if w[1] < 1.0:
            return {"state": "move", "title": "검사 AI 판독", "detail": f"정상 비드와의 차이, 한계 {limit:.2f} mm", "used": [(0, "limit_mm", limit, src)]}
        top = ", ".join(f"{s[2]:.2f}" for s in e["spots"])
        return {"state": "bad" if top else "ok", "title": f"정상과 다른 곳 {len(e['spots'])}곳",
                "detail": f"차이 {top} mm > 한계 {limit:.2f} mm" if top else f"모든 자리가 한계 {limit:.2f} mm 안", "used": [(i, "spots", e["spots"], src), (0, "limit_mm", limit, src)]}

    def overlay(img, cam, now):
        w = scanning(now)
        if w is None:
            return img
        key = f"{fail['segment']}_{w[0]}"
        s, z, score = (maps[f"{m}_{key}"] for m in ("s", "z", "score"))
        edge = np.stack([cam.project(at(s, y)) for y in (-0.007, 0.007)], 1)         # 행마다 비드 양쪽 가장자리의 화면 위치
        img = hud.scan_paint(img, edge, score, limit, w[1])
        for x0, x1, v in scans[w[0]][1]["spots"]:
            if s[0] + w[1] * np.ptp(s) >= x1:
                q = cam.project(np.array([at(x, y) for x in (x0 - 5, x1 + 5) for y in (-0.006, 0.006)]))
                img = hud.box(img, (*q.min(0), *q.max(0)), f"{v:.2f} mm")
        return hud.scan_strip(img, z, score, limit, w[1])
    return Shot(fx, cuts, camera, "공장동 데크 · 1G · AMR", text, overlay, bloom=0.05)


def K_S11(stage, take, a):
    """AMR 데크 (밤): 끝으로 갈수록 벌어지는 틈. 아크를 끄고 훑어 재고 → 그 틈에 맞춘 층수와 속도로 채운다.

    K-S12 도 이 장면이다: 기록에 LEVEL(마지막 층 앞에서 다시 잰 높이)이 있으면 셋째 층 끝에서 시작해, 다시 재고 층을 늘려 채우는 것을 보여 준다.

    오른쪽 아래 그림은 기록(FILL_PLAN, LEVEL)의 잰 값과 테이크에 남은 계획 그대로다. 판이 벌어진 모양은 실행 때의 것(run_offline.uneven_gap)."""
    from pxr import Gf, UsdLux
    from run_offline import uneven_gap
    from weldsim import hud
    from weldsim.bead import laid_levels, pass_levels
    from weldsim.executor import GRIND
    from weldsim.groove import groove_of
    from weldsim.isaac import night, plant_view
    from weldsim.isaac.amr import build_deck
    from weldsim.isaac.weld_fx import WeldFX
    from weldsim.sensor import seam_frame
    d = UsdLux.DomeLight.Define(stage, "/World/sky")
    d.CreateIntensityAttr(45.0); d.CreateColorAttr(Gf.Vec3f(0.42, 0.58, 1.0))
    plant_view.ground(stage)
    wps, seam, ev, t, arc, meta = take["wps"], take["seam"], take["events"], take["t"], take["arc_pass"], take["meta"]
    i0, plan = next((i, e) for i, e in enumerate(ev) if e["step"] == "FILL_PLAN")
    L, s0 = plan["s_mm"][-1] / 1000, meta["gap_from_m"]                        # 이 구간의 길이와, 이음 줄에서의 시작 자리
    along = 1000 * s0 + next(e for e in ev[i0:] if e["step"] == "WELD")["along_mm"]       # 로봇이 이음 방향으로 밀려 선 만큼 비드도 옆에 놓였다
    moved_wps = replace(wps, gap_mm=[[s + along for s in wps.gap_mm[0]], wps.gap_mm[1]],
                        filled_mm=wps.filled_mm and [wps.filled_mm[0], [s + along for s in wps.filled_mm[1]], *wps.filled_mm[2:]])
    E = np.array(meta["site_error"])
    build_deck(stage, [seam.part(s0, s0 + L).transformed(np.linalg.inv(E))], groove_of(replace(wps, gap_mm=None)), E, uneven_gap(*meta["gap_mm"], L, meta["seed"]))
    fx = WeldFX(stage, moved_wps, seam)
    fx.melt_yield = melt = meta.get("melt_yield", 1.0)
    fx.arc_intensity *= 8.0                                      # H-R1 과 같은 보기용 값
    fx.arc.GetRadiusAttr().Set(0.004)
    fx.lift = fx.top_mm / 1000 + 0.003
    shower = night.Shower(stage, _TakeArc(take), 500, width_m=0.0004, floor_z=seam.points[0, 2] + wps.thickness_mm / 1000)
    shower.SHUTTER, shower.speed = 1 / 90, 0.55 * shower.speed
    n, tan = seam.surface_normal, (seam.points[-1] - seam.points[0]) / seam.length
    side = np.cross(n, tan)
    at = lambda x, y=0.0, z=0.0: seam.points[0] + (s0 + x * L) * tan + y * side + (wps.thickness_mm / 1000 + z) * n          # noqa: E731
    night.lamp(stage, "/World/rim", at(0.5) + 2.6 * side - 2.4 * tan + 2.2 * n, night.WARM, 1.6e5, 0.25, at(0.5, 0.4, 0.4), 34.0)
    night.lamp(stage, "/World/key", at(0.5) - 2.2 * side + 1.8 * tan + 1.9 * n, night.WHITE, 2.4e5, 0.30, at(0.5), 60.0)
    night.lamp(stage, "/World/graze", at(1.0) - 0.5 * side + 1.2 * tan + 0.7 * n, night.WHITE, 5.0e4, 0.08, at(0.5), 60.0)      # 홈 속까지 드는 빛
    night.haze(30.0, height=30.0)

    tp, SCAN, STILL = plan["sim_t"], L * 1000 / 20.0, 0.04
    done = next(e for e in ev[i0:] if e["step"] in ("INSPECT", "REPAIR") and e["passed"])["sim_t"]
    cuts, work = [(tp - SCAN, tp, 5.0), (tp, tp + 2.2 * STILL, STILL)], (t > tp) & (t < done)
    runs = []
    for kind in (arc == GRIND, arc >= 0):
        i = np.flatnonzero(work & kind)
        runs += [(t[r[0]], t[r[-1]]) for r in np.split(i, np.flatnonzero((np.diff(t[i]) > 1.0) | (np.diff(arc[i]) != 0)) + 1) if len(r)]
    runs.sort()
    for j, (x, y) in enumerate(runs):                         # 첫 층과 마지막 층은 천천히, 사이는 빨리
        cuts.append((x, y, max(1.0, round((y - x) / (3.6 if j in (0, wps.passes - 1) else 1.8)))))
    level = next((e for e in ev[i0:] if e["step"] == "LEVEL"), None)
    tl = level["sim_t"] if level else -1.0
    if level:
        third = max(y for _, y in runs if y < tl)
        cuts = [(third - 36.0, third, 24.0), (tl - SCAN, tl, 5.0), (tl, tl + 2.8 * STILL, STILL), *((x, y, max(1.0, round((y - x) / 3.6))) for x, y in runs if x > tl)]
        rows = ("셋째 층까지의 높이 [mm]", 8, 12, 1, [("계획", level["planned_mm"], (150, 156, 164)), ("잰 값", level["level_mm"], hud.COLORS["weld"])])
    cuts.append((done, done + 3.0, 1.0))
    looking = lambda now: now < tp or tl - SCAN - 1.0 < now < tl                      # 아크를 끄고 훑는 중            # noqa: E731

    def place(now):
        """(테이크 번호, 토치 또는 레이저의 이음 위치 [mm], 로봇이 아는 좌표)."""
        k = int(np.searchsorted(t, now, side="right")) - 1
        x = take["laser"][k] if looking(now) and len(take["laser"]) else take["arc"][k][None]
        x = x[np.isfinite(x).all(axis=1)]
        return k, (seam_frame(seam, np.median(x, axis=0))[0] * 1000 - along) if len(x) else 0.0

    def camera(cam, u, now):
        k, _ = place(now)
        shower.set([take["arc"][k] + 0.008 * n], [n], now)
        e = float(np.clip((now - done) / 2.6, 0, 1))
        e = e * e * (3 - 2 * e)
        cam.look(at(1.0 - 0.45 * e, 0.07, 0.15) + (0.17 - 0.03 * e) * tan, at(0.72 - 0.35 * e, -0.035, 0.0), focal_mm=30, fstop=a.fstop)      # 넓은 끝에서 홈을 따라 본다

    def overlay(img, cam, now):
        k, mm = place(now)
        mm = float(np.clip(mm, 0, 1000 * L)) if now < done else 500 * L
        if now < tp:
            return hud.fill_panel(img, plan, mm, groove_of(wps, mm), [], scanning=True)
        p = int(arc[k])
        if level:
            on = p if p >= 0 else wps.passes if now >= done else 3
            heights = [float(laid_levels(wps, q, mm, melt)[1]) for q in range(min(on + 1, wps.passes))]
            seen = now > third                                                         # 다시 재기 전에는 처음 잰 틈을 보여 준다
            return hud.fill_panel(img, level if seen else plan, mm, groove_of(wps, mm), heights[:on], heights[on] if p >= 0 else None, looking(now), rows if seen else None, laid=True)
        tops = [float(pass_levels(wps, q, mm)[1]) for q in range(p if 0 <= p else wps.passes if now >= done else 0)]
        return hud.fill_panel(img, plan, mm, groove_of(wps, mm), tops, float(pass_levels(wps, p, mm)[1]) if p >= 0 else None)
    return Shot(fx, cuts, camera, "공장동 데크 · 1G · AMR", None, overlay, bloom=0.05)


def outdoors(stage, sky: str, lux: float, sun_deg, sun: float, color):
    """하늘 그림 + 해 + 흙바닥."""
    from weldsim.isaac import plant_view as v
    v.ground(stage)
    v.Sky(stage).set({sky: lux}, sun_deg, sun, color)


def daylight_arc(fx):
    """햇빛 아래 2~3 m 떨어진 카메라: 홈 속의 아크는 안 보이고 눈부심만 보인다 → 빛을 키워 판 윗면에 둔다 (보기용)."""
    fx.arc_intensity *= 12.0
    fx.arc.GetRadiusAttr().Set(0.006)
    fx.lift = fx.top_mm / 1000 + 0.004
    return fx


def follow(take, seconds: float = 1.2):
    """베이스 위치를 매끄럽게 고른 것. 반환: 테이크 시각 → 위치 (추적 카메라가 걸음마다 흔들리지 않게)."""
    t, x = take["t"], take["base"][:, :3, 3]
    w = max(3, round(seconds / float(np.median(np.diff(t)))) | 1)
    k = np.hanning(w + 2)[1:-1]
    k /= k.sum()
    pad = np.pad(x, ((w // 2, w // 2), (0, 0)), mode="edge")
    y = np.column_stack([np.convolve(pad[:, j], k, "valid") for j in range(3)])
    return lambda now: np.array([np.interp(now, t, y[:, j]) for j in range(3)])


def K_S5(stage, take, a):
    """로봇개: 파이프랙 계단을 오르고 → 멈춰 서서 용접."""
    from run_offline import make_seam
    from weldsim.groove import groove_of
    from weldsim.isaac.dog import build_rack
    from weldsim.isaac.weld_fx import WeldFX
    outdoors(stage, "dusk", 1400.0, (205, 12), 2700.0, (1.0, 0.66, 0.40))
    build_rack(stage, make_seam("rack"), groove_of(take["wps"]), np.array(take["meta"]["site_error"]))
    fx = daylight_arc(WeldFX(stage, take["wps"], take["seam"]))
    t, x, at = take["t"], take["base"][:, 0, 3], follow(take)
    climb = t[np.argmax(x > -4.2)]
    arc = t[np.argmax(take["arc_pass"] == 0)]
    p = take["seam"].points.mean(axis=0)

    def camera(cam, u, now):
        if now < arc - 1:
            c, k = at(now), (now - climb) / 3.2
            cam.look(c + [1.9 - 0.5 * k, -3.0, -0.35 + 0.25 * k], c + [0.05, 0, -0.05], focal_mm=28, fstop=a.fstop)
        else:
            k = (now - arc) / 3.2
            cam.look(p + [1.55 - 0.15 * k, 0.80, 0.62 - 0.05 * k], p + [-0.30, 0.0, 0.24], focal_mm=30, fstop=a.fstop)       # 통로 위, 로봇개 앞
    return Shot(fx, [(climb, climb + 3.2, 1.0), (arc + 6.0, arc + 9.2, 1.0)], camera, "파이프랙 통로 · 1G · 로봇개", bloom=0.06)


def K_S7(stage, take, a):
    """AMR: 공장동 데크 위를 돌며 구간마다 용접."""
    from run_offline import make_seam
    from weldsim.groove import groove_of
    from weldsim.isaac.amr import build_deck
    from weldsim.isaac.weld_fx import WeldFX
    outdoors(stage, "day", 560.0, (150, 38), 1900.0, (1.0, 0.95, 0.88))
    build_deck(stage, [make_seam("deck")], groove_of(take["wps"]), np.array(take["meta"]["site_error"]))
    fx = daylight_arc(WeldFX(stage, take["wps"], take["seam"]))
    t, k, at = take["t"], take["arc_pass"], follow(take, 0.8)
    seg = [g for g in np.split(np.flatnonzero(k == 0), np.flatnonzero(np.diff(np.flatnonzero(k == 0)) > 1) + 1) if len(g)]
    end = [t[np.flatnonzero((k == 1) & (t < (t[seg[i + 1][0]] if i + 1 < len(seg) else np.inf)))[-1]] for i in range(len(seg))]

    def camera(cam, u, now):
        c = at(now)
        cam.look(c + [1.6 - 0.9 * u, -2.2, 0.95], c + [0.0, -0.25, 0.12], focal_mm=30, fstop=a.fstop)
    # 첫 구간 끝 → 다음 구간으로 주행 → 둘째 구간 용접
    return Shot(fx, [(end[0] - 1.0, end[0], 1.0), (end[0], t[seg[1][0]], max(1.0, round((t[seg[1][0]] - end[0]) / 3.0))),
                     (t[seg[1][0]], t[seg[1][0]] + 1.5, 1.0)], camera, "공장동 데크 · 1G · AMR", bloom=0.06)


def steel_frame(stage, ring, groove, E: np.ndarray):
    """짓고 있는 철골 건물 1층: 용접할 기둥(실제 홈 있음)은 가운데, 나머지 기둥·보·바닥 판은 배경. 8 m 격자는 가상 치수다."""
    from weldsim.isaac import scene
    from weldsim.isaac.night import floods
    from weldsim.isaac.people import person
    from weldsim.site.builder import Site
    from weldsim.site.dressing import light_tower, tower_crane
    from weldsim.site.usd import write
    top, bay = 9.0, 8.0
    scene.add_groove_plates(stage, "/World/plate", ring, groove, half_width=(ring.points[0, 2] - 0.02, top - ring.points[0, 2]), T=E, look="primer")
    s, grid = Site(0), range(-2, 4)
    s.box((4, 4, -0.15), (6 * bay, 6 * bay, 0.3), "concrete", 0.0)
    for i in grid:
        for j in grid:
            p = np.array([i * bay, j * bay, 0.0])
            if i or j:
                s.box(p + [0, 0, top / 2], (0.4, 0.4, top), "primer", 0.0)
                s.box(p + [0, 0, 0.02], (0.7, 0.7, 0.04), "steel", 0.0)
            for z in (4.2, 8.4):
                for d in np.eye(3)[:2]:
                    if max(i + d[0], j + d[1]) <= grid[-1]:
                        s.beam(p + 0.2 * d + [0, 0, z], p + (bay - 0.2) * d + [0, 0, z], 0.6, 0.25, "primer", 0.0)
                if i < grid[-1] and j < grid[-1] and (z < 5 and i < 0 or z > 5 and i + j < -1):      # 데크 판은 일부만 깔려 하늘이 보인다
                    s.box(p + [bay / 2, bay / 2, z + 0.34], (bay, bay, 0.08), "galva", 0.0)
    for k in range(5):                                            # 들어 올리기를 기다리는 보
        s.beam((-5.5, 3.0 + 0.45 * k, 0.45), (-5.5 + 5.5, 3.0 + 0.45 * k, 0.45), 0.5, 0.25, "primer", 0.0)
    for x in (-4.8, -1.0):
        s.box((x, 3.9, 0.1), (0.2, 2.6, 0.2), "ore", 0.0)
    tower_crane(s, (34, 40), 46.0, 38.0, 215.0, 24.0, 22.0)
    lamps = [light_tower(s, (-4.5, -5.0), 4.0, (0, 0, 0.8), 0.045), light_tower(s, (-11.0, 5.0), 5.0, (0, 0, 1.0), 0.06, warm=True),
             light_tower(s, (6.0, 13.0), 5.0, (0, 0, 1.0), 0.06, warm=True)]
    write(stage, s.at(1.0), "/World/frame")
    floods(stage, lamps)
    person(stage, "/World/inspector", (-3.2, 1.4, 0.0), -25.0)


def K_S9(stage, take, a):
    """철골 기둥 현장이음: 바퀴 로봇이 모서리를 돌며 용접하고, 물러나 다음 모서리로 돌아가서 다시 아크를 켠다."""
    from pxr import Gf, UsdGeom
    from run_offline import make_seam
    from weldsim.groove import groove_of
    from weldsim.isaac.weld_fx import WeldFX
    outdoors(stage, "dusk", 1300.0, (150, 14), 1700.0, (1.0, 0.66, 0.42))
    UsdGeom.XformCommonAPI(stage.GetPrimAtPath("/World/land")).SetTranslate(Gf.Vec3d(850, 60, -0.25))      # 콘크리트 바닥과 같은 높이면 둘이 번갈아 비친다
    steel_frame(stage, make_seam("column"), groove_of(take["wps"]), np.array(take["meta"]["site_error"]))
    fx = daylight_arc(WeldFX(stage, take["wps"], take["seam"]))
    t, k, at = take["t"], take["arc_pass"], follow(take, 0.8)
    last = int(take["wps"].passes) - 1
    starts = [i for i in np.flatnonzero((k[1:] == 0) & (k[:-1] != 0)) + 1 if t[min(i + 900, len(t) - 1)] - t[i] < 60]
    ev = [e for e in take["events"] if e["step"] == "MOVE_BASE"]
    weld0, gone, there = next(i for i in starts if t[i] > ev[1]["sim_t"]), t[np.flatnonzero((k == last) & (t < ev[-1]["sim_t"]))[-1]], ev[-1]["sim_t"]
    i1 = next(i for i in range(weld0, len(t)) if k[i] == last)
    c = take["base"][weld0][:3, 3] * [1, 1, 0]
    c = 0.2 * np.sqrt(2) * c / np.linalg.norm(c) + [0, 0, take["seam"].points[0, 2]]           # 첫 구간의 모서리
    t_c = t[i1:][np.argmin(np.linalg.norm(take["arc"][i1:i1 + 6000] - c, axis=1))]
    again = t[next(i for i in range(len(t)) if t[i] > there and k[i] == 0)]
    out = c * [1, 1, 0] / np.linalg.norm(c[:2])
    side, glow = np.cross([0, 0, 1.0], out), (fx.arc_intensity * 3.0, fx.lift + 0.010)

    def camera(cam, u, now):
        if now < gone:
            v = (now - t_c) / 8.0
            cam.look(c + 0.50 * side * (1 - 0.15 * v) + 0.40 * out + [0, 0, 0.26], c + 0.02 * out - [0, 0, 0.02], focal_mm=42, fstop=a.fstop)
        else:
            fx.arc_intensity, fx.lift = glow                      # 넓은 화면에서는 아크가 작다 → 빛을 더 키운다 (보기용)
            fx.arc.GetRadiusAttr().Set(0.012)
            v = np.clip((now - gone) / (there - gone), 0, 1)
            cam.look([2.3 - 0.9 * v, -3.3 - 0.2 * v, 1.15], 0.45 * at(now) * [1, 1, 0] + [0, 0, 0.92], focal_mm=26, fstop=a.fstop)
    fast = max(1.0, float(round((there - gone) / 3.2)))
    return Shot(fx, [(t_c - 5.0, t_c + 10.0, 5.0), (gone, there, fast), (again, again + 1.8, 1.0)], camera, "철골 기둥 현장이음 · 2G · AMR", bloom=0.03)


def moved(take, T: np.ndarray) -> dict:
    """테이크를 통째로 T 만큼 옮긴 것. 관절각·시각·아크는 그대로다 (같은 장면에 기록 둘을 놓을 때)."""
    R, p = T[:3, :3], T[:3, 3]
    return {**take, "base": T @ take["base"], "arc": take["arc"] @ R.T + p, "seam": take["seam"].transformed(T),
            "laser": (take["laser"] @ R.T + p).astype(np.float32) if len(take["laser"]) else take["laser"]}


def see_through(stage, path: str, color, metallic: float, roughness: float):
    """투명도를 도중에 바꿀 수 있는 재질. 반환: (재질, 투명도 입력). UsdPreviewSurface 는 처음에 불투명이면 나중에 바꿔도 안 비친다."""
    import carb
    from pxr import Gf, Sdf, UsdShade
    for k in ("raytracing", "pathtracing"):
        carb.settings.get_settings().set(f"/rtx/{k}/fractionalCutoutOpacity", True)
    m, f = UsdShade.Material.Define(stage, path), Sdf.ValueTypeNames.Float
    s = UsdShade.Shader.Define(stage, f"{path}/pbr")
    s.SetSourceAsset("OmniPBR.mdl", "mdl"); s.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
    s.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    s.CreateInput("metallic_constant", f).Set(metallic)
    s.CreateInput("reflection_roughness_constant", f).Set(roughness)
    s.CreateInput("enable_opacity", Sdf.ValueTypeNames.Bool).Set(True)
    knob = s.CreateInput("opacity_constant", f)
    knob.Set(1.0)
    m.CreateSurfaceOutput("mdl").ConnectToSource(s.ConnectableAPI(), "out")
    return m, knob


def K_S8(stage, take, a):
    """연료탱크 엑스레이: 진공발 로봇이 벽을 걸어 다음 자리로 가고, 용접을 시작하면 벽이 비쳐 안쪽 로봇까지 보인다. 두 로봇은 물리로 따로 실행한 기록 두 개다."""
    from pxr import Gf, UsdGeom
    from run_offline import make_seam
    from weldsim import hud
    from weldsim.executor import grinder_mount
    from weldsim.groove import groove_of
    from weldsim.isaac import scene
    from weldsim.isaac.weld_fx import WeldFX
    from weldsim.sensor import LaserLine
    from weldsim.site.builder import Site
    from weldsim.site.usd import write
    from weldsim.take import load_take
    outdoors(stage, "dusk", 420.0, (-52, 12), 1100.0, (1.0, 0.66, 0.42))
    wps, groove, inner = take["wps"], groove_of(take["wps"]), load_take(Path(a.take).with_name("vacuum_wall_in.npz"))
    z, ground = 1.5, 1.5 - 4.0                                                    # 테이크의 벽은 이음이 땅에서 1.5 m, 탱크의 첫 원주 이음은 4.0 m
    for g in ("land", "land_far"):
        UsdGeom.XformCommonAPI(stage.GetPrimAtPath(f"/World/{g}")).SetTranslate(Gf.Vec3d(0, 0, ground))
    R, d, half = 24.0, groove.depth_mm / 1000, 0.70                               # half: 홈 판의 반 너비 (용접선 1 m + 양끝 0.2 m)
    root, phi, w = R - d, 2.4 / R, half / R                                       # 안팎 홈이 벽 두께 가운데에서 만난다 (X 홈). 안쪽 로봇은 벽을 따라 2.4 m 옆
    axis, Rs = np.array([-root, 0.0]), float(np.hypot(R, half))                   # 홈 판은 평평하다 → 둥근 벽이 판의 양끝과 높이가 같게
    err, err2 = (np.array(k["meta"]["site_error"]) for k in (take, inner))        # 탱크를 바깥쪽 기록의 실제 자리에 맞추고, 안쪽 기록은 실제 홈이 탱크 벽에 오게 옮긴다

    def face(ang, sg):
        """탱크 축 둘레 ang 자리의 벽면 좌표계. sg: 바깥면 1, 안쪽 면 -1."""
        c, s = np.cos(ang), np.sin(ang)
        return np.array([[sg * c, -sg * s, 0, root * (c - 1)], [sg * s, sg * c, 0, root * s], [0, 0, 1, 0], [0, 0, 0, 1.0]])

    steel = (0.34, 0.37, 0.40), 0.35, 0.42
    wall, k1 = see_through(stage, "/World/xray", *steel)
    plate, k2 = see_through(stage, "/World/xray_plate", *steel)
    bevel, k3 = see_through(stage, "/World/xray_bevel", (0.5, 0.5, 0.5), 0.9, 0.33)
    for name, ang in (("a", 0.0), ("b", phi)):
        for side in (1, -1):
            path = f"/World/plate_{name}_{'out' if side > 0 else 'in'}"
            scene.add_groove_plates(stage, path, make_seam("wall"), groove, half_width=2.797, T=err @ face(ang, side))
            for m in ("left", "right"):
                scene.bind(stage.GetPrimAtPath(f"{path}/{m}"), plate)
                scene.bind(stage.GetPrimAtPath(f"{path}/{m}_bevel"), bevel)

    cell, full = Site(0), 0.327                                                   # 용접을 기다리는 두 단. 로봇 두 대 자리는 위의 홈 판이 채운다
    for k in range(2):
        z0, off = ground + 1.2 + 2.8 * k, 0.15 * k
        near = [(-0.32, -w), (w, phi - w), (phi + w, 0.45)]
        far = np.concatenate([[0.45], np.arange(0.45 + full - off, 2 * np.pi - 0.40, full), [2 * np.pi - 0.32]])
        for mat, spans in (("cladding", near), ("steel", list(zip(far, far[1:])))):
            for b, e in spans:
                cell.panel(axis, z0, z0 + 2.8, Rs, Rs, b, e, 2 * d, mat, 0.0, f"{mat}_{k}")
    cell.rod((*axis, ground), (*axis, ground + 1.2), R + 2, "concrete", 0.0)
    write(stage, cell.at(1.0), "/World/cell")
    scene._xform_from_matrix(stage.GetPrimAtPath("/World/cell"), err)
    scene.bind(stage.GetPrimAtPath("/World/cell/panel_cladding"), wall)

    take2, ctwd = moved(inner, err @ face(phi, -1) @ np.linalg.inv(err2)), wps.ctwd_mm / 1000
    pose2, arm2 = puppet(stage, "vacuum", a.arm_usd, "/World/inner")
    scene.add_laser_sensor(stage, arm2, LaserLine().mount(ctwd))
    slide2 = scene.add_grinder(stage, arm2, grinder_mount(ctwd))
    fx, fx2 = daylight_arc(WeldFX(stage, wps, take["seam"])), daylight_arc(WeldFX(stage, wps, take2["seam"], root="/World/weld_in", seed=1))
    for f in (fx, fx2):
        f.arc_intensity *= 3.0
        f.arc.GetRadiusAttr().Set(0.011)
        f.lift += 0.010
    ev = take["events"]                                                           # 걷기: 가장 멀리 간 이동. 앞 기록의 시각부터 이동이 끝난 시각까지
    far = max((i for i, e in enumerate(ev) if e["step"] == "MOVE_BASE"), key=lambda i: ev[i]["waypoints"])
    go, stop = ev[far - 1]["sim_t"], ev[far]["sim_t"]
    weld = take["t"][np.argmax((take["arc_pass"] == 1) & (take["t"] > stop))] + 12.0      # 걸어간 자리에서 둘째 패스를 용접하는 중
    fast = float(np.ceil((stop - go) / 4.0))
    cuts = [(go, stop, fast), (weld, weld + 5.0, 1.0)]
    walk_s = (stop - go) / fast
    start = take2["t"][np.argmax(take2["arc_pass"] == 1)] + 12.0                   # 안쪽 로봇은 그동안 둘째 패스를 용접한다
    t, at = take2["t"], [int(np.argmax(take2["arc_pass"] >= 0))]
    mid = np.array([0.0, 1.35, z])

    def camera(cam, u, now):
        end = int(np.searchsorted(t, start + (now - go if now <= stop else stop - go + now - weld), side="right")) - 1
        warm = max(np.searchsorted(t, t[end] - 0.8), end - 60)
        for i in range(at[0], end + 1):
            fx2.update(t[i], take2["q"][i], take2["base"][i], take2["arc"][i], take2["arc_pass"][i], draw=i >= warm)
        at[0] = max(at[0], end + 1)
        pose2(take2, end)
        slide2(take2["grinder"][end])
        fx2.show_laser(take2["laser"][end] if len(take2["laser"]) else None)
        e = np.clip((u * (walk_s + 5.0) - walk_s - 0.6) / 1.0, 0, 1)
        clear = 0.86 * e * e * (3 - 2 * e)
        k1.Set(float(1 - clear))
        for k in (k2, k3):                                                        # 홈 판은 안팎 두 장이 겹친다 → 한 장을 더 투명하게
            k.Set(float(1 - np.sqrt(clear)))
        cam.look(mid + [3.9 - 0.4 * u, -2.2 + 0.7 * u, -1.1 + 0.15 * u], mid + [0, 0.05, 0.22], focal_mm=26, fstop=a.fstop)

    def line(now):
        """걷는 동안은 앞 구간의 판정 대신 '이동' 을 띄운다."""
        if now <= stop:
            return {"state": "move", "title": "이동", "detail": "", "used": []}
        return hud.lines_at(ev, now, int(take["arc_pass"][np.searchsorted(take["t"], now, side="right") - 1]))
    return Shot(fx, cuts, camera, "연료탱크 원주 이음 · 2G · 9% Ni강 · 진공발 스파이더 (바깥쪽 로봇)", line, bloom=0.06)


def target_line(stage, take, lift: float = 0.001):
    """도면(BIM)이 말하는 용접선: 판 윗면에서 lift [m] 위의 청록색 선."""
    from pxr import UsdGeom, UsdShade
    from weldsim.groove import groove_of
    from weldsim.isaac.weld_fx import emissive_material
    plan = take["seam"].transformed(np.linalg.inv(np.array(take["meta"]["site_error"])))
    line = UsdGeom.BasisCurves.Define(stage, "/World/target")
    top = plan.points + plan.surface_normal * (groove_of(take["wps"]).depth_mm / 1000 + lift)
    line.CreateTypeAttr("linear"); line.CreateWidthsAttr([0.0016]); line.SetWidthsInterpolation("constant")
    line.CreatePointsAttr([tuple(map(float, x)) for x in top]); line.CreateCurveVertexCountsAttr([len(top)])
    UsdShade.MaterialBindingAPI.Apply(line.GetPrim()).Bind(emissive_material(stage, "/World/target_mat", (0.2, 2.6, 3.4)))


def K_S1(stage, take, a):
    """나눈 화면: 왼쪽 = 도면(BIM) 위치의 판과 목표선, 오른쪽 = 실제 홈. 레이저가 홈을 찾아 토치가 옮겨 간다."""
    from pxr import UsdGeom, UsdLux
    from weldsim import hud
    from weldsim.groove import groove_of
    from weldsim.isaac import scene
    shot = phase1_closeup(stage, take, a)                       # 조명·바닥·실제 판은 같다
    UsdLux.DomeLight(stage.GetPrimAtPath("/World/sky")).GetIntensityAttr().Set(650.0)
    E, n = np.array(take["meta"]["site_error"]), take["seam"].surface_normal
    plan = take["seam"].transformed(np.linalg.inv(E))
    scene.add_groove_plates(stage, "/World/plan", plan, groove_of(take["wps"]))
    for k in ("left", "right", "left_bevel", "right_bevel"):     # 도면 쪽은 한 가지 푸른색
        scene.bind(stage.GetPrimAtPath(f"/World/plan/{k}"), scene.pbr_material(stage, "/World/plan_mat", (0.05, 0.16, 0.30), 0.0, 0.6))
    target_line(stage, take)

    def view(show, hide):
        def f():
            for path, on in ((show, True), (hide, False)):
                UsdGeom.Imageable(stage.GetPrimAtPath(path)).GetVisibilityAttr().Set("inherited" if on else "invisible")
        return f
    seen = take["t"][np.argmax(np.isfinite(take["laser"]).any((1, 2)))]
    i, q = next((i, e) for i, e in enumerate(take["events"]) if e["step"] == "QUALIFY")
    tan = np.diff(plan.points[:2], axis=0)[0]
    tan /= np.linalg.norm(tan)
    c = (plan.points[0] + take["seam"].points[0]) / 2 + 0.03 * tan

    def camera(cam, u, now):
        cam.look(c + (0.40 - 0.05 * u) * tan + 0.20 * np.cross(n, tan) + 0.36 * n, c + 0.05 * tan + 0.01 * n, focal_mm=40, fstop=a.fstop)      # 레이저가 앞서 가는 쪽

    def text(now):
        if now < seen + 1.2:
            return {"state": "move", "title": "도면(BIM) 위치로 접근", "detail": "", "used": []}
        lat, up = q["offset_lateral_mm"], q["offset_normal_mm"]
        return {"state": "weld", "title": "레이저로 잰 현장 오차", "detail": f"옆 {lat:.1f} mm · 높이 {up:.1f} mm",
                "used": [(i, "offset_lateral_mm", lat), (i, "offset_normal_mm", up)]}
    label = lambda img, cam, now: hud.label(hud.label(img, "도면 (BIM)", 0.0), "실제 홈", 0.5)          # noqa: E731
    return Shot(shot.fx, [(max(seen - 2.0, 0.0), max(seen - 2.0, 0.0) + 6.0, 1.0)], camera, "고정 OPTi3 · 1G", text, label,
                views=(view("/World/plan", "/World/plate"), view("/World/plate", "/World/plan")))


def K_S2(stage, take, a):
    """토치 매크로: 첫 패스가 홈 바닥을 채우고, 둘째 패스가 그 위를 덮는다."""
    shot = phase1_closeup(stage, take, a)
    seam, v, n = take["seam"], take["wps"].travel_speed_mm_s / 1000, take["seam"].surface_normal
    start = [take["t"][np.argmax(take["arc_pass"] == p)] for p in (0, 1)]
    tan = np.diff(seam.points[:2], axis=0)[0]
    tan /= np.linalg.norm(tan)
    side = np.cross(n, tan)

    def camera(cam, u, now):
        p = int(now >= start[1])
        c = seam.sample(np.array([v * (now - start[p])]))[0][0] - 0.010 * tan + n * 0.004 * p
        d = 0.185 - 0.02 * u
        cam.look(c + d * (-(0.62 - 0.30 * p) * tan - (0.46 + 0.22 * p) * side + 0.64 * n), c, focal_mm=70, fstop=a.fstop)
    return Shot(shot.fx, [(start[0] + 20, start[0] + 23, 1.0), (start[1] + 26, start[1] + 29, 1.0)], camera, "고정 OPTi3 · 1G")


def K_S3(stage, take, a):
    """검사 카메라 시점: 비드를 훑다가 기록된 기공 자리에 네모를 친다. 카메라 위치와 조명은 연출 (실행에는 카메라가 없다)."""
    from pxr import Gf, UsdGeom, UsdLux
    from weldsim import hud
    from weldsim.bead import pass_levels
    from weldsim.isaac.scene import bind, pbr_material
    fx = K_S5(stage, take, a).fx                                # 같은 파이프랙
    ev, seam = take["events"], take["seam"]
    i, e = next((i, e) for i, e in enumerate(ev) if e["step"] == "INSPECT" and any(d["kind"] == "porosity" for d in e["defects"]))
    d = next(d for d in e["defects"] if d["kind"] == "porosity")
    n, wps = seam.surface_normal, take["wps"]
    p = np.array(d["position"]) + n * pass_levels(wps, wps.passes - 1)[1] / 1000      # 비드 윗면
    pore = UsdGeom.Sphere.Define(stage, "/World/pore")           # 기록된 자리·크기 그대로의 구멍
    pore.CreateRadiusAttr(d["size_mm"] / 2000)
    UsdGeom.XformCommonAPI(pore).SetTranslate(Gf.Vec3d(*map(float, p)))
    bind(pore.GetPrim(), pbr_material(stage, "/World/pore_mat", (0.012, 0.011, 0.010), 0.0, 0.9))
    tan = (seam.points[-1] - seam.points[0]) / seam.length
    side = np.cross(n, tan)
    t0, shown = e["sim_t"] + 0.2, e["sim_t"] + 1.6               # 검사가 끝난 뒤부터. 네모는 카메라가 그 자리에 온 다음
    ring = UsdLux.RectLight.Define(stage, "/World/ring_light")   # 검사 카메라에 달린 조명
    ring.CreateWidthAttr(0.10); ring.CreateHeightAttr(0.10); ring.CreateIntensityAttr(26000.0)
    UsdGeom.Xformable(ring).AddTransformOp().Set(Gf.Matrix4d(*np.vstack([np.column_stack([np.array([tan, np.cross(n, tan), n]), np.zeros(3)]),
                                                                        [*(p + 0.30 * n - 0.06 * side), 1]]).flatten().tolist()))

    def camera(cam, u, now):
        c = p - tan * 0.07 * (1 - min(1.0, 2.2 * u)) ** 2
        cam.look(c + 0.17 * n - 0.05 * side, c, focal_mm=38, fstop=a.fstop, up=tan)

    def text(now):
        if now < shown:
            return {"state": "move", "title": "비드 검사 중", "detail": "", "used": []}
        return {"state": "bad", "title": "기공 검출", "detail": f"porosity {d['size_mm']:.1f} mm · " + ("허용 범위 안" if e["passed"] else "불합격"), "used": [(i, "defects", e["defects"])]}

    def box(img, cam, now):
        if now < shown:
            return img
        r = 0.007
        c = cam.project(np.array([p + r * (x * tan + y * side) for x in (-1, 1) for y in (-1, 1)]))
        return hud.box(img, (*c.min(0), *c.max(0)), f"porosity {d['size_mm']:.1f} mm")
    return Shot(fx, [(t0, t0 + 4.0, 1.0)], camera, "로봇개 검사 카메라", text, box)


# ---------- 시연영상 (STORYBOARD 3장): 테이크를 처음부터 끝까지 재생하고 옆에 실행 기록을 흘린다. 자르지 않고 배속만 쓴다
def demo(take, fx, camera, header: str, speed: float, live=None, bloom: float = 0.0) -> Shot:
    from weldsim import hud
    ev, t = take["events"], take["t"]
    cuts, at = [], 0.0
    for s in [e["sim_t"] for e in ev if e["step"] in ("INSPECT", "REPAIR")]:          # 판정이 나온 뒤 2초는 실제 속도로
        cuts += [(at, s, speed), (s, s + 2.0, 1.0)]
        at = s + 2.0
    if at < t[-1]:
        cuts.append((at, float(t[-1]), speed))
    line = lambda now: hud.activity(ev, now, int(take["arc_pass"][np.searchsorted(t, now, side="right") - 1]))          # noqa: E731
    panel = lambda img, cam, now: hud.log_panel(img, ev, now, line(now)["step"], take["meta"]["record"], live(now) if live else "")      # noqa: E731
    return Shot(fx, cuts, camera, header, line, panel, bloom)


def D1(stage, take, a):
    """전체 흐름 한 바퀴: 스파이더가 철피에서 이동 → 용접 → 검사 → 보수 → 기록."""
    from weldsim.isaac.weld_fx import WeldFX
    furnace(stage, take)
    fx = WeldFX(stage, take["wps"], take["seam"])
    p, n, up = take["seam"].points.mean(axis=0), take["seam"].surface_normal, np.array([0, 0, 1.0])
    out = np.cross(up, n)
    camera = lambda cam, u, now: cam.look(p + 2.1 * n + 0.8 * out + 0.55 * up, p - 0.42 * out + 0.12 * n - 0.02 * up, focal_mm=30)      # noqa: E731
    return demo(take, fx, camera, "철피 세로 이음 · 3G · 자석발 스파이더", 4.0)


def D2(stage, take, a):
    """도면 오차를 넣은 실행: 청록 선이 도면 위치, 로봇은 레이저로 잰 실제 홈을 따라간다."""
    from pxr import UsdLux
    shot = phase1_closeup(stage, take, a)
    UsdLux.DomeLight(stage.GetPrimAtPath("/World/sky")).GetIntensityAttr().Set(900.0)
    target_line(stage, take, 0.004)                             # 실제 판이 도면보다 높아도 묻히지 않게
    seam = take["seam"]
    p, n = seam.points.mean(axis=0), seam.surface_normal
    tan = (seam.points[-1] - seam.points[0]) / seam.length
    camera = lambda cam, u, now: cam.look(p + 0.46 * tan - 0.34 * np.cross(n, tan) + 0.36 * n, p + 0.05 * n, focal_mm=34)      # noqa: E731
    shift = np.array(take["meta"]["site_error"])[:3, 3] * 1000
    return demo(take, shot.fx, camera, "고정 OPTi3 · 1G · 도면 오차 주입", 4.0,
                live=lambda now: f"넣은 도면 오차  x {shift[0]:.1f} · y {shift[1]:.1f} · z {shift[2]:.1f} mm")


def D4(stage, take, a):
    """로봇개: 지면 → 계단 → 통로 → 서서 용접. 멈춘 뒤 몸통이 얼마나 쏠리는지 같이 띄운다."""
    fx = K_S5(stage, take, a).fx
    t, k, at = take["t"], take["arc_pass"], follow(take)
    end = next(e["sim_t"] for e in take["events"] if e["step"] == "RECORD")
    arrive = next(e["sim_t"] for e in take["events"] if e["step"] == "MOVE_BASE")
    p = take["seam"].points.mean(axis=0)

    def camera(cam, u, now):
        if arrive <= now <= end + 2:                              # 통로 위, 로봇개 앞
            cam.look(p + [1.75, 0.95, 0.72], p + [-0.34, 0.0, 0.22], focal_mm=28)
            return
        c = at(now)
        on = float(np.clip((c[0] - 2.0) / 3.0, 0, 1))             # 통로에서는 배관 다발 위로 올라간다
        cam.look(c + [2.0, -3.4 - 0.4 * on, 0.5 + 1.5 * on], c + [0.1, 0, -0.1], focal_mm=28)

    def live(now):
        i = np.searchsorted(t, now, side="right") - 1
        if k[i] < 0:
            return ""
        on = i - np.argmax(k[i::-1] != k[i]) + 1                  # 이 패스의 아크를 켠 때
        return f"몸통 쏠림 {np.linalg.norm(take['base'][i, :3, 3] - take['base'][on, :3, 3]) * 1000:.1f} mm (이 패스의 아크를 켠 뒤)"
    return demo(take, fx, camera, "파이프랙 통로 · 1G · 로봇개", 6.0, live, bloom=0.06)


SHOTS = {"H-R1": H_R1, "H-R2": H_R2, "D1": D1, "D2": D2, "D4": D4, "phase1_closeup": phase1_closeup, "K-S1": K_S1, "K-S2": K_S2, "K-S3": K_S3, "K-S4": K_S4, "K-S5": K_S5, "K-S7": K_S7, "K-S8": K_S8, "K-S9": K_S9, "K-S11": K_S11, "K-S12": K_S11}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shot", choices=SHOTS)
    ap.add_argument("--take", required=True)
    ap.add_argument("--arm-usd", default=str(ROOT / "assets" / "opti3.usd"))
    ap.add_argument("--still", type=float, nargs="*", help="컷 안의 시각 [s]. 주면 PNG 만 저장")
    ap.add_argument("--res", type=int, nargs=2, default=(1920, 1080))
    ap.add_argument("--spp", type=int, default=0, help="패스 트레이싱 표본 수 (0 = 실시간 렌더)")
    ap.add_argument("--subframes", type=int, default=4)
    ap.add_argument("--bloom", type=float, default=0.01)
    ap.add_argument("--fstop", type=float, default=0.0)
    ap.add_argument("--no-extract", action="store_true", help="AMR: 흄 흡입을 끈 모습. 첫 컷만 <컷>_off.mp4 로 (비교용)")
    a = ap.parse_args()

    from weldsim.isaac import app as simapp
    simapp.launch(headless=True)
    from PIL import Image
    from run_offline import LEAN
    from weldsim import hud
    from weldsim.executor import grinder_mount
    from weldsim.isaac import scene
    from weldsim.isaac.camera import FilmCamera, VideoWriter
    from weldsim.sensor import LaserLine
    from weldsim.take import load_take

    take = load_take(a.take)
    record = ROOT / take["meta"].get("record", "")
    take["events"] = hud.load_events(record) if record.is_file() else []
    stage = simapp.new_stage_with_physics()
    surface = take["meta"].get("surface")
    pose, arm_root = puppet(stage, take["meta"]["base"], a.arm_usd, surface=surface)
    ctwd = take["wps"].ctwd_mm / 1000
    if len(take["laser"]):
        scene.add_laser_sensor(stage, arm_root, LaserLine(lean_deg=LEAN.get(surface, 0.0)).mount(ctwd))
    slide = scene.add_grinder(stage, arm_root, grinder_mount(ctwd))
    shot = SHOTS[a.shot](stage, take, a)
    if a.no_extract:
        a.shot, shot.cuts = a.shot + "_off", shot.cuts[:1]
    fx = shot.fx
    smoke = None
    if take["meta"]["base"] == "amr":                            # 흡입 장치는 바퀴 로봇에만 싣는다
        from run_offline import make_base
        from weldsim.isaac.fume_fx import Extraction
        smoke, to_amr = Extraction(stage, arm_root, glow=shot.haze, sucks=not a.no_extract), np.linalg.inv(make_base("amr", None, surface).mount_offset)
    cam = FilmCamera(stage, a.res)
    render_mode(a.spp, shot.bloom or a.bloom)
    sub = max(1, -(-a.spp // 32)) + 1 if a.spp else a.subframes      # +1: 로봇은 호스·카메라보다 한 번 늦게 그려진다. 딱 맞게 찍으면 달릴 때 호스가 떨어져 보인다

    out = ROOT / "renders"
    T, times = take["t"], shot.times()
    still = a.still is not None
    want = sorted({min(int(x * FPS), len(times) - 1) for x in a.still}) if still else range(len(times))
    has_hud = bool(take["events"]) and "sim_t" in take["events"][-1]
    if not still:
        video = VideoWriter(out / f"{a.shot}.mp4", a.res, FPS)
        video_hud = VideoWriter(out / f"{a.shot}_hud.mp4", a.res, FPS) if has_hud else None
        shown = (out / f"{a.shot}.hud.jsonl").open("w", encoding="utf-8")
        shown.write(json.dumps({"take": a.take, "record": take["meta"].get("record")}, ensure_ascii=False) + "\n")
    i, marks = int(np.argmax(take["arc_pass"] >= 0)), None
    for n, k in enumerate(want):
        now = times[k]
        end = int(np.searchsorted(T, now, side="right")) - 1     # 아크가 켜지기 전이면 아래 반복은 돌지 않는다
        warm = max(np.searchsorted(T, now - 0.8), end - 60)     # 불꽃이 쌓일 시간
        while i <= end:
            fx.update(T[i], take["q"][i], take["base"][i], take["arc"][i], take["arc_pass"][i], draw=i >= warm)
            if smoke:
                smoke.update(T[i], take["q"][i], take["base"][i], take["arc"][i], take["arc_pass"][i])
            i += 1
        pose(take, end)
        slide(take["grinder"][end])
        if len(take["laser"]):
            fx.show_laser(take["laser"][end] if take["arc_pass"][end] >= -1 else None)
        line = None if not has_hud else shot.line(now) if shot.line else hud.lines_at(take["events"], now, int(take["arc_pass"][end]))
        if line and not shot.line:
            bad = defects_at(take["events"], now) if line["state"] == "bad" else []      # 갈아내기 시작하면 지운다
            if bad != marks:
                fx.mark_defects(bad)
                marks = bad
        shot.camera(cam, k / max(len(times) - 1, 1), now)
        if smoke:
            smoke.draw(take["q"][end], take["base"][end], take["base"][end] @ to_amr, cam.eye)
        parts = []
        for view in shot.views or (None,):
            if view:
                view()
            capture(sub + (16 if n == 0 or still else 0))
            parts.append(cam.frame().copy())
        q = a.res[0] // 4
        img = parts[0] if len(parts) == 1 else np.hstack([x[:, q:3 * q] for x in parts])
        if len(parts) > 1:
            img[:, 2 * q - 1:2 * q + 1] = 235                   # 가운데 경계선
        if line:
            speed = shot.speed(now)
            over = shot.overlay(img, cam, now) if shot.overlay else img
            over = hud.draw(over, line, shot.header + ("  ·  정지 화면" if speed < 0.1 else f"  ·  {speed:g}배속" if speed != 1 else ""))
        if still:
            p = out / "stills" / f"{a.shot}_{k / FPS:05.2f}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(over if line else img).save(p)
            print("OK", p.name, flush=True)
            continue
        video.add(img)
        if line:
            video_hud.add(over)
            shown.write(json.dumps({"frame": k, "sim_t": round(float(now), 4), **line}, ensure_ascii=False) + "\n")
        if k % FPS == 0:
            print(f"렌더 {k}/{len(times)}", flush=True)
    if not still:
        for v in (video, video_hud):
            if v:
                v.close()
        shown.close()
        print("저장:", video.path, video.frames, "프레임")
    simapp.close()


def defects_at(events, t) -> list:
    """시각 t 에 아직 남아 있는 불합격 결함의 위치."""
    v = [e for e in events if e["step"] in ("INSPECT", "REPAIR") and e.get("sim_t", 1e9) <= t]
    return [] if not v or v[-1]["passed"] else [d["position"] for d in v[-1]["defects"]]


if __name__ == "__main__":
    main()
