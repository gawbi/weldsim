"""넓은 컷 렌더: 단지 전경·타임랩스·야경 (STORYBOARD 1·2·3·5·6막). 로봇 셀 근접 컷은 shots.py.

    ~/isaacsim62_env/bin/python -m weldsim.isaac.wide A-S1
    ... T-S2 --still 2 5 8       # 컷 안의 그 시각 PNG 만

구조물·로봇·아크의 위치와 시기는 현장 생성기의 일정, 화면 숫자는 logs/plant 기록의 합계(weldsim/stats.py)다.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
FPS = 30
ARM = str(ROOT / "assets" / "opti3.usd")
NIGHT = 6000.0                                       # 밤하늘 돔 밝기 (조리개를 연 셈)
SCALE_P = 0.40                                       # 3막의 시점: 로봇이 16~32 m 높이에 고루 붙어 있다
BF = np.array([550.0, 0.0, 0.0])                     # 고로 자리 (site/plant.py build_site)


def ease(u):
    u = np.clip(u, 0, 1)
    return u * u * (3 - 2 * u)


def lerp(a, b, u):
    return (1 - u) * np.asarray(a, float) + u * np.asarray(b, float)


class Wide:
    """컷의 공통 부분: 현장 + 로봇 무리 + 하늘. 하위 클래스가 seconds 와 at(u, t, cam) 을 정한다."""
    seconds = 10.0
    label = ""                                       # 화면 구석 표기 ("연출")
    bloom, subframes = 0.02, 6
    spp = 0                                          # 패스 트레이싱 표본 수 (0 = 실시간 렌더)
    near = None                                      # 카메라가 땅 가까이 가는 곳 (고운 흙을 덧댄다)

    def __init__(self, stage, only: str = "", **crew_kw):
        from weldsim.isaac import plant_view as v
        from weldsim.site.crew import crew
        from weldsim.site.plant import build_site
        self.v, self.plan = v, build_site(0)
        self.site = v.GrowingSite(stage, self.plan)
        v.ground(stage, self.near)
        self.sky = v.Sky(stage)
        self.crew = v.Crew(stage, self.pick(crew(self.plan, only)), ARM, **crew_kw)

    def pick(self, robots):
        return robots

    def post(self, img, cam, t):
        return img

    def day(self, hour: float, gain: float = 1.0):
        """시각(0~24)에 맞는 하늘과 해."""
        e = 58 * np.sin((hour - 6) / 12 * np.pi)                  # 고도 [도]
        az = 180 - (hour - 6) / 12 * 180                          # 서쪽에서 동쪽으로 돈다 (카메라 쪽에서 비치게)
        d = ease((e - 4) / 22)
        low = ease((e + 9) / 11) * (1 - d)                        # 해가 낮을 때는 조리개를 여는 셈으로 전체를 밝힌다
        mix = {"day": 1000 * d, "dusk" if hour > 12 else "dawn": 1700 * low, "night": NIGHT * (1 - ease((e + 12) / 14))}
        warm = lerp((1.0, 0.64, 0.38), (1.0, 0.95, 0.88), ease(e / 25))
        sky = {k: gain * x for k, x in mix.items()}
        moon = ease((-e - 8) / 10)
        if moon > 0:
            self.sky.set(sky, (60, 35), gain * 260 * moon, (0.55, 0.70, 1.0))
        else:
            self.sky.set(sky, (az, max(e, 0.5)), gain * (1500 + 2500 * low) * ease((e + 1) / 10), warm)
        self.v.fog(self.sky.haze, 900.0, 0.3)
        return d, low


class A_S1(Wide):
    """아크 별자리: 야간, 2 km 높이에서 아주 느린 하강."""
    bloom = 0.06

    def __init__(self, stage):
        super().__init__(stage, arc_size_m=1.5, models=False, lights=160, lux=3e8, gain=110)
        self.site.set(0.5, moving=False)

    def at(self, u, t, cam):
        self.sky.set({"night": 12000.0}, (60, 35), 130.0, (0.55, 0.70, 1.0))        # 달빛
        self.v.fog(density=0.0)
        eye = lerp((600, -1150, 1750), (620, -1000, 1560), ease(u))
        self.crew.set(0.5, t, eye)
        cam.look(eye, (610, 60, 0), focal_mm=50)


class T_S1(Wide):
    """고로 구역 고정 하이앵글: 빈 부지 → 철피가 층층이 올라간다."""
    seconds = 12.0
    near = (560.0, 10.0)

    def __init__(self, stage):
        super().__init__(stage, only="BF", arc_size_m=0.22, lights=24, lux=4e6)

    def at(self, u, t, cam):
        p = 0.02 + 0.60 * u
        self.site.set(p)
        self.day(7.5 + 9.5 * u)
        eye = np.array([484.0, -86.0, 62.0])
        self.crew.set(p, t, eye)
        cam.look(eye, (556, 6, 24), focal_mm=30)


class T_S2(Wide):
    """단지 전체 공중 선회: 진척 0.3 → 0.9, 낮밤이 두 번 바뀐다."""

    def __init__(self, stage):
        super().__init__(stage, arc_size_m=0.9, models=False, lights=60, lux=6e6)

    def at(self, u, t, cam):
        p = 0.30 + 0.60 * u
        self.site.set(p)
        self.day((8.0 + 48 * u) % 24)
        a = np.radians(lerp(-128, -78, ease(u)))
        c = np.array([860.0, 60.0, 0.0])
        eye = c + [820 * np.cos(a), 820 * np.sin(a), 330]
        self.crew.set(p, t, eye)
        cam.look(eye, c + [0, 0, 20], focal_mm=28)


class T_S3(Wide):
    """고로 정면: 마지막 철피 패널이 내려앉으며 시간이 실시간으로 느려진다."""
    seconds = 8.0

    def __init__(self, stage):
        super().__init__(stage, only="BF", arc_size_m=0.12, lights=24, lux=2e6)
        last = max((p for p in self.plan.panels if p["name"].startswith("BF_")), key=lambda p: p["t_on"])
        self.end = last["t_on"] + self.v.DROP_P
        a = (last["a0"] + last["a1"]) / 2
        self.out = np.array([np.cos(a), np.sin(a), 0])
        self.look = BF + last["r0"] * self.out + [0, 0, (last["z0"] + last["z1"]) / 2]

    def at(self, u, t, cam):
        p = self.end - 0.10 * (1 - u) ** 3
        self.site.set(p)
        self.day(15.2 + 1.6 * u)
        side = np.cross([0, 0, 1.0], self.out)
        eye = self.look + (26 - 13 * ease(u)) * self.out + (8 - 4 * ease(u)) * side + [0, 0, 6.5 * (1 - ease(u / 0.7))]       # 위쪽 보(z 50 m) 아래로 내려온다
        self.crew.set(p, t, eye)
        cam.look(eye, self.look - [0, 0, 2.0 * (1 - ease(u))], focal_mm=35)


class S_S1(Wide):
    """고로 밑동의 사람: 태블릿을 보는 관리자 한 명, 뒤로 47 m 높이의 철피."""
    seconds = 4.0
    near = (548.0, -40.0)
    man = np.array([541.5, -41.0, 0.0])

    def __init__(self, stage):
        from weldsim.isaac.people import person
        super().__init__(stage, only="BF", arc_size_m=0.06, lights=40, lux=9e5)
        person(stage, "/World/manager", self.man + [0, 0, 0.02], -62, "tablet")
        self.site.set(SCALE_P, moving=False)

    def at(self, u, t, cam):
        self.sky.set({"dusk": 1500.0}, (205, 9), 2600, (1.0, 0.62, 0.36))
        self.v.fog(self.sky.haze, 300.0, 0.2)
        eye = self.man + lerp((-0.9, -5.6, 0.75), (-0.6, -5.0, 0.65), ease(u))
        self.crew.set(SCALE_P, t, eye)
        cam.look(eye, eye + [1.6, 10.0, lerp(2.9, 3.5, ease(u))], focal_mm=19)


class S_S2(Wide):
    """철피를 따라 위로: 높이마다 스파이더가 붙어 용접한다."""
    seconds = 11.0

    def __init__(self, stage):
        super().__init__(stage, only="BF", arc_size_m=0.035, lights=40, lux=9e5)
        self.site.set(SCALE_P, moving=False)

    def at(self, u, t, cam):
        self.sky.set({"dusk": 1500.0}, (205, 9), 2600, (1.0, 0.62, 0.36))
        self.v.fog(self.sky.haze, 300.0, 0.2)
        z = 8.0 + 16 * ease(u)
        eye = BF + [-13.0, -24.0, z]
        self.crew.set(SCALE_P, t, eye)
        cam.look(eye, BF + [-1.5, -6.5, z + 7.0 - 2.0 * u], focal_mm=30)


class C_S2(Wide):
    """단지 오버레이: 기록에서 계산한 누적 수치."""
    seconds = 7.0

    def __init__(self, stage):
        from weldsim.stats import load_jobs
        super().__init__(stage, arc_size_m=0.7, models=False, lights=80, lux=5e6)
        self.jobs = load_jobs()

    def at(self, u, t, cam):
        self.p = 0.35 + 0.30 * ease(u)
        self.site.set(self.p)
        self.sky.set({"dusk": 900 * (1 - 0.6 * u), "night": NIGHT * u}, (200, 2), 900 * (1 - u), (1.0, 0.6, 0.34))
        self.v.fog(self.sky.haze, 600.0, 0.25)
        eye = lerp((330, -330, 170), (420, -420, 230), ease(u))
        self.crew.set(self.p, t, eye)
        cam.look(eye, (720, 10, 10), focal_mm=30)

    def numbers(self) -> dict:
        from weldsim.stats import plant_totals
        return plant_totals(progress=round(self.p, 4), jobs=self.jobs)


class E_S1(Wide):
    """첫 출선: 출선구가 달아오르다가 쇳물이 터져 나와 탕도를 따라 카메라 쪽으로 흐른다. 유체 계산이 아닌 연출."""
    seconds = 9.0
    OPEN = 3.6                                         # 출선구가 달아오르다가 열리는 시각 [s]
    label = "연출"
    bloom = 0.05

    def __init__(self, stage):
        from weldsim.isaac.people import person
        from weldsim.isaac.tapping import Tapping
        super().__init__(stage, only="BF", models=False)
        self.site.set(1.1)
        self.tap = Tapping(stage, BF + [8.35, 0, 6.5], 5.0)
        for k, (x, y, yaw, pose) in enumerate([(564.2, 4.0, 235, "stand"), (565.5, 3.5, 225, "tablet"), (567.1, 4.2, 215, "look_up")]):
            person(stage, f"/World/manager_{k}", (x, y, 5.0), yaw, pose, k % 2)

    def at(self, u, t, cam):
        self.sky.set({"night": NIGHT}, (60, 35), 60.0, (0.55, 0.70, 1.0))
        self.v.fog(density=0.0)
        self.crew.arcs.set([None] * len(self.crew.robots), t)
        self.tap.set(t - self.OPEN)
        cam.look(lerp((576.5, -4.6, 7.0), (574.6, -4.0, 6.7), ease(u)), (561.5, 0.9, 6.3), focal_mm=32)

    def post(self, img, cam, t):
        from weldsim.isaac.tapping import heat_haze
        f = self.tap.front(t - self.OPEN)
        if f <= 0.2:
            return img
        c = cam.project(self.tap.land + np.array([[x, y, z] for x in (-3.0, min(f, 9.0)) for y in (-0.6, 0.6) for z in (0.2, 2.6)]))
        return heat_haze(img, (*c.min(axis=0), *c.max(axis=0)), t)


class E_S2(Wide):
    """엔딩: 고로에서 위성 높이까지 물러난다. 아크가 하나씩 꺼지고 해가 뜬다."""
    seconds = 9.0
    label = "연출"

    def __init__(self, stage):
        super().__init__(stage, arc_size_m=0.9, models=False, lights=80, lux=5e6)
        self.site.set(1.1)
        self.off = np.random.default_rng(4).uniform(0.15, 0.95, len(self.crew.robots))

    def at(self, u, t, cam):
        e = ease(u)
        self.sky.set({"night": NIGHT * (1 - e), "dawn": 100 + 1200 * e}, (12, 1 + 7 * e), 2800 * e, (1.0, 0.66, 0.42))
        self.v.fog(self.sky.haze, 900.0, 0.12)
        k = e ** 1.6
        eye = BF + lerp((-60, -75, 35), (-250, -1150, 1150), k)
        s = [None if u > o or (w := r.at(0.5)[1]) is None else w.real.points.mean(axis=0) for r, o in zip(self.crew.robots, self.off)]
        self.crew.arcs.size = float(lerp(0.3, 1.2, k))
        self.crew.arcs.set(s, t, eye)
        cam.look(eye, lerp(BF + [0, 0, 32], (850, 90, 0), k), focal_mm=30)


def ring(deg: float, r: float, z: float) -> np.ndarray:
    """고로 축에서 본 자리."""
    return BF + [r * np.cos(np.radians(deg)), r * np.sin(np.radians(deg)), z]


class H_S1(Wide):
    """대표 장면 (밤): 고로 밑에서 사람과 함께 올려다본다. 로봇·아크는 편성표 그대로, 크레인·조명·비계·불티·안개는 무대 장치 (night.py)."""
    seconds = 6.0
    bloom, spp, subframes = 0.05, 512, 18
    p = 0.5
    eye, look = ((537.5, -43.0, 0.5), (538.1, -41.2, 0.5)), ((547.0, -13.0, 14.5), (547.6, -11.2, 15.0))      # 컷의 처음 → 끝
    focal, man, yaw = 18, (534.6, -29.3, 0.03), 62
    haze_m, arc_m, spark_m, shutter, fill = 240.0, 0.17, 0.014, 1 / 20, 0.0
    gap, sparks = 0.0, 120                           # 로봇 사이 최소 거리 [m], 아크 하나의 불티 수

    def __init__(self, stage):
        from weldsim.isaac import night
        from weldsim.isaac.people import person
        from weldsim.site.crew import crew
        from weldsim.site.dressing import night_set, road_masts
        from weldsim.site.usd import write
        super().__init__(stage, only="BF", arc_size_m=self.arc_m, lights=94, lux=9e6, gain=400)
        self.site.set(self.p, moving=False)
        self.far = self.v.Crew(stage, [r for r in crew(self.plan) if not r.structure.startswith("BF")], ARM, arc_size_m=0.35, models=False,
                               gain=160, root="/World/arcs_far")
        extra, items, red = night_set()
        masts = road_masts(extra)
        write(stage, extra.at(1.0), "/World/dressing")
        night.wet_yard(stage, (550, -20), 480.0)
        night.floods(stage, items)
        if self.fill:                                # 로봇을 밝히는 보조등 (가까운 컷)
            night.lamp(stage, "/World/flood/fill_0", (534, -19, 20), night.WHITE, 6e6 * self.fill, 0.25, (549, -7, 31), 50.0)
            night.lamp(stage, "/World/flood/fill_1", (567, -17, 19), night.WARM, 9e6 * self.fill, 0.25, (553, -7, 31), 50.0)
        bulb = np.array(night.WARM) * 60
        night.glow_balls(stage, "/World/masts", masts, 0.7, bulb)
        for k, q in enumerate(masts):
            night.lamp(stage, f"/World/mast_light/l{k}", q, night.WARM, 1.5e6, 0.5)
        night.glow_balls(stage, "/World/bulbs", night.posts(self.plan, self.p, 3), 0.07, bulb)
        night.glow_balls(stage, "/World/far_bulbs", night.far_lights(self.plan, self.p, 900, keep=lambda q: np.hypot(*(q[:2] - BF[:2])) > 70), 0.35, bulb)
        night.glow_balls(stage, "/World/red", red, 0.22, (30, 0.7, 0.35))
        rings = [(z, BF[:2], np.interp(z, [4, 12, 16, 20, 44, 48], [8.2, 8.2, 9.4, 9.4, 6.4, 6.4]) + 2.7) for z in np.arange(11, 48, 7.0)]
        self.shower = night.Shower(stage, self.crew.arcs, self.sparks, width_m=self.spark_m, rings=rings)
        self.shower.SHUTTER = self.shutter
        if self.man is not None:
            person(stage, "/World/manager", self.man, self.yaw, "look_up")
        night.haze(self.haze_m)

    def pick(self, robots):
        """gap 안에 붙어 선 로봇은 한 대만 남긴다 (편성표는 이음만 보고 자리를 나눠서, 가까이서 보면 겹친다)."""
        out, at = [], []
        for r in robots:
            T = r.at(self.p)[0]
            if T is not None and all(np.linalg.norm(T[:3, 3] - q) > self.gap for q in at):
                out.append(r); at.append(T[:3, 3])
        return out

    def at(self, u, t, cam):
        self.sky.set({"overcast": 2500.0}, (60, 35), 40.0, (0.55, 0.70, 1.0))
        self.crew.set(self.p, t, BF + [0, -20, 30])
        self.far.set(self.p, t)
        jobs = [r.at(self.p)[1] for r in self.crew.robots]
        P = [None if s is None else s.real.points.mean(axis=0) + 0.05 * s.real.surface_normal for s in jobs]
        self.shower.set(P, [None if s is None else s.real.surface_normal for s in jobs], t)
        cam.look(lerp(*self.eye, ease(u)), lerp(*self.look, ease(u)), focal_mm=self.focal)


class H_S2(H_S1):
    """대표 장면 (밤): 25 m 높이 발판. 머리 위에서 스파이더들이 용접하고 불티가 사람 옆으로 쏟아진다."""
    eye, look = (ring(-122, 15.2, 25.7), ring(-120, 14.6, 26.1)), (ring(-84, 9.0, 29.6), ring(-84, 9.0, 30.2))
    focal, man, yaw = 19, ring(-99, 10.8, 25.06), 55
    haze_m, arc_m, spark_m, shutter, fill = 110.0, 0.11, 0.006, 1 / 40, 0.5
    gap, sparks = 1.1, 320


class H_S3(H_S1):
    """대표 장면 (밤): 비 갠 마당에 비친 고로와 단지의 불빛."""
    eye, look = ((452, -96, 9), (462, -92, 8)), ((610, 20, 30), (610, 20, 29))
    focal, man = 26, None
    haze_m, arc_m, spark_m = 1500.0, 0.20, 0.020


class H_S4(H_S1):
    """C-S2 의 밤 판: 물러나며 단지 전체의 불빛과 기록에서 계산한 누적 수치를 보여 준다. 불빛은 처음 공정률의 구조물에만 있다."""
    seconds, p = 7.0, 0.35
    eye, look = ((505, -78, 12), (470, -150, 52)), ((566, 0, 24), (610, 10, 4))
    focal, man = 24, None
    haze_m, arc_m, spark_m, sparks = 700.0, 0.25, 0.018, 120

    def __init__(self, stage):
        from weldsim.stats import load_jobs
        super().__init__(stage)
        self.jobs = load_jobs()

    def at(self, u, t, cam):
        self.p = 0.35 + 0.30 * ease(u)
        self.site.set(self.p)
        super().at(u, t, cam)

    numbers = C_S2.numbers


SHOTS = {c.__name__.replace("_", "-"): c for c in (A_S1, T_S1, T_S2, T_S3, S_S1, S_S2, C_S2, E_S1, E_S2, H_S1, H_S2, H_S3, H_S4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shot", choices=SHOTS)
    ap.add_argument("--still", type=float, nargs="*", help="컷 안의 시각 [s]. 주면 PNG 만 저장")
    ap.add_argument("--res", type=int, nargs=2, default=(1920, 1080))
    ap.add_argument("--subframes", type=int, default=0)
    ap.add_argument("--spp", type=int, default=None, help="패스 트레이싱 표본 수 (기본: 컷마다 정한 값, 0 = 실시간 렌더)")
    a = ap.parse_args()

    from weldsim.isaac import app as simapp
    simapp.launch(headless=True)
    from PIL import Image
    from weldsim import hud
    from weldsim.isaac.camera import FilmCamera, VideoWriter
    from weldsim.isaac.shots import capture, render_mode
    stage = simapp.new_stage_with_physics()
    shot = SHOTS[a.shot](stage)
    cam = FilmCamera(stage, a.res)
    render_mode(0, shot.bloom)
    spp = shot.spp if a.spp is None else a.spp
    n = round(shot.seconds * FPS)
    still = a.still is not None
    out = ROOT / "renders"
    numbers = hasattr(shot, "numbers")
    if not still:
        video = VideoWriter(out / f"{a.shot}.mp4", a.res, FPS)
        video_hud = VideoWriter(out / f"{a.shot}_hud.mp4", a.res, FPS) if numbers else None
        shown = (out / f"{a.shot}.stats.jsonl").open("w", encoding="utf-8") if numbers else None
    for j, k in enumerate([min(round(x * FPS), n - 1) for x in a.still] if still else range(n)):
        shot.at(k / max(n - 1, 1), k / FPS, cam)
        if j == 0:
            capture(40)                              # 예열은 실시간 렌더로: 하늘 그림이 덜 읽힌 동안의 하얀 빛이 패스 트레이싱의 간접광 캐시에 남지 않게
            render_mode(spp, shot.bloom)
            shot.at(k / max(n - 1, 1), k / FPS, cam)
        capture((a.subframes or shot.subframes) + (40 if still and not spp else 0))
        img = shot.post(cam.frame(), cam, k / FPS)
        if shot.label:
            img = hud.tag(img, shot.label)
        row = shot.numbers() if numbers else None
        over = hud.totals(img, row) if numbers else img
        if still:
            p = out / "stills" / f"{a.shot}_{k / FPS:05.2f}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(over).save(p)
            print("OK", p.name, flush=True)
            continue
        video.add(img)
        if numbers:
            video_hud.add(over)
            shown.write(json.dumps({"frame": k, **row}, ensure_ascii=False) + "\n")
        if k % FPS == 0:
            print(f"렌더 {k}/{n}", flush=True)
    if not still:
        for x in (video, video_hud, shown):
            if x:
                x.close()
        print("저장:", video.path, video.frames, "프레임")
    simapp.close()


if __name__ == "__main__":
    main()
