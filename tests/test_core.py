import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import run_offline  # noqa: E402
from weldsim.wps import load_wps, WPS, WeavingSpec  # noqa: E402
from weldsim.seam import Seam, pipe_seam, position_of, site_shift, torch_trajectory, seam_points_from_poses, weave_offset  # noqa: E402
from weldsim.robot import Q_HOME, load_chain  # noqa: E402
from weldsim.bases import FixedBase, WheeledAMR, Quadruped, MagneticSpider, VacuumSpider  # noqa: E402
from weldsim.bases.spider_legs import CrawlGait, SpiderLegs  # noqa: E402
from weldsim.surface import ShellSurface  # noqa: E402
from weldsim.bead import bead_cross_section, build_bead, pass_levels, weave_centerline, Bead, Defect  # noqa: E402
from weldsim.groove import VGroove, groove_of  # noqa: E402
from weldsim.heat import glow_rgb, weld_temperature  # noqa: E402
from weldsim.sensor import _nearest, LaserLine, make_tracker, seam_frame  # noqa: E402
from weldsim.take import Take, load_take  # noqa: E402
from weldsim.inspection import inspect  # noqa: E402
from weldsim.executor import GRIND, GRINDER_STROKE_M, KinematicExecutor, grinder_mount  # noqa: E402
from weldsim.workflow import SegmentWeld, WeldWorkflow, WorkflowConfig, State, blocking  # noqa: E402


@pytest.fixture
def wps():
    return load_wps(ROOT / "config" / "wps" / "1G.json")


def test_wps_heat_input(wps):
    # 0.8 * 25 V * 220 A / (1000 * 5 mm/s) = 0.88 kJ/mm
    assert wps.heat_input() == pytest.approx(0.88)
    assert wps.validate() == []


def test_wps_out_of_range(wps):
    bad = replace(wps, travel_speed_mm_s=1.0)        # 입열량 4.4 kJ/mm
    assert any("입열량" in e for e in bad.validate())


def test_trajectory_follows_seam_without_weaving(wps):
    w = replace(wps, weaving=WeavingSpec())
    seam = Seam(np.array([[0, 0, 0.4], [0.2, 0, 0.4]]), [0, 0, 1])
    t, poses = torch_trajectory(seam, w, dt=0.1)
    arc = seam_points_from_poses(poses, w)
    assert np.allclose(arc[:, 1], 0, atol=1e-9)
    assert np.allclose(arc[:, 2], 0.4, atol=1e-9)
    # 토치 z 축은 판재 안쪽(-z) 성분을 가져야 함
    assert np.all(poses[:, 2, 2] < 0)
    # 끝점까지 감
    assert arc[-1, 0] == pytest.approx(0.2, abs=w.travel_speed_mm_s / 1000 * 0.1 + 1e-9)


def test_weaving_amplitude(wps):
    t = np.linspace(0, 4, 2000)
    lat, _ = weave_offset(t, wps)
    assert lat.max() == pytest.approx(wps.weaving.amplitude_mm / 1000, rel=1e-3)
    assert lat.min() == pytest.approx(-wps.weaving.amplitude_mm / 1000, rel=1e-3)


def test_ik_roundtrip():
    chain = load_chain()
    assert chain.dof == 6
    q_true = np.array([0.3, 0.6, 1.2, 0.8, -0.4, 0.2])
    T = chain.fk(q_true)
    q, ok, err = chain.ik(T, Q_HOME, iters=300, free_tool_roll=False)
    assert ok and err < 1e-3


def test_torch_tip_matches_cad(wps):
    """관절 0 에서 아크 점(TCP + CTWD) = 팀 토치 장면의 weld_tip 월드 좌표."""
    T = load_chain().fk(np.zeros(6))
    assert np.allclose(T[:3, 3] + T[:3, 2] * wps.ctwd_mm / 1000, [0.186, 0.0003, 1.2705], atol=2e-4)


def test_bead_grows_with_wire_feed(wps):
    w1, h1 = bead_cross_section(wps)
    w2, h2 = bead_cross_section(replace(wps, wire_feed_mm_s=wps.wire_feed_mm_s * 1.5))
    assert w2 * h2 > w1 * h1


def test_inspection_rejects_crack(wps):
    b = Bead(defects=[Defect("crack", np.zeros(3), 1.0)])
    r = inspect(b, wps, np.zeros(10), seam_length_m=0.5)
    assert not r.passed


@pytest.mark.parametrize("n, ok", [(2, True), (3, False)])
def test_porosity_count_at_the_limit(wps, n, ok):
    """0.5 m 원호를 꺾은선으로 재면 0.49999 m → 정확히 4.0/m 인 것이 '4.0/m > 4.0/m' 로 떨어지면 안 된다."""
    b = Bead(defects=[Defect("porosity", np.zeros(3), 0.5)] * n)
    assert inspect(b, wps, np.zeros(10), seam_length_m=0.49999).passed == ok


WALL = Seam(np.array([[0, 0, 1.2], [0, 0, 1.7]]), [1, 0, 0])
CEILING = Seam(np.array([[0, -0.25, 2.5], [0, 0.25, 2.5]]), [0, 0, -1])
CONE = ShellSurface(np.zeros(2), 6.0, 1.2, -0.12)                    # 위로 좁아지는 고로 철피
SHELL = Seam(np.array([[6.0, 0, 1.2], [5.94, 0, 1.7]]), [1, 0, 0.12])


def spider_on(seam, **kw):
    sp = MagneticSpider(**kw)
    sp.move_to(sp.approach_pose(seam))
    return sp


@pytest.mark.parametrize("seam,surface,orient", [(WALL, None, "wall"), (CEILING, None, "ceiling"), (SHELL, CONE, "wall")])
def test_spider_statics(seam, surface, orient):
    sp = spider_on(seam, surface=surface)
    r = sp.worst_adhesion(sp.pose, sp.surface_at(seam))
    assert all(v["ok"] and v["orientation"] == orient for v in r.values()) and sp.feasibility(seam) == []
    assert r["보행(한 발 뗌)"]["slip_margin"] < r["정지"]["slip_margin"]
    assert len(spider_on(seam, surface=surface, magnet_force_n=280).feasibility(seam)) == 2


def test_adhesion_hand_calc():
    """천장에 네 발: 당기는 힘 = 무게. 무게중심이 가운데면 발마다 W/4."""
    sp = MagneticSpider()
    body = spider_on(CEILING).pose
    feet, n = sp.legs.stand(body, sp.surface_at(CEILING))
    W = (30 + 13.9) * 9.81
    r = sp.adhesion_check(body, feet, n)
    assert 0.8 < r["pull_margin"] / (800 / (2 * W / 4)) <= 1.0         # 팔이 10 cm 앞에 있어 앞발이 조금 더 당겨진다
    assert sp.adhesion_check(body, feet[:3], n[:3])["pull_margin"] < r["pull_margin"]


def test_isaac_spider_does_not_take_the_name_gap():
    """실행기는 베이스에 gap 이 있으면 '팔과 피할 것의 거리'로 부른다. 발의 틈이 같은 이름이라 철피·탱크의 물리 실행이 12-13 부터 멈춰 있었다."""
    from weldsim.isaac.spider import IsaacSpider
    assert not hasattr(IsaacSpider, "gap")


def test_rated_magnet_still_holds_enough_on_paint_and_curves():
    """자석은 틈 1 mm 에서 7 % 로 떨어진다. 정격은 프라이머가 있고 가장 휜 철피(열풍로, 반경 4.6 m)에서도 판정에 쓰는 힘이 나와야 한다."""
    bare = MagneticSpider(coat_m=0.0)
    assert bare.hold(1e-3) / bare.hold(0.0) == pytest.approx(0.07, abs=0.005)
    stove = ShellSurface(CONE.axis_xy, 4.6)
    p, n = stove.project(np.array([CONE.axis_xy[0] + 4.6, CONE.axis_xy[1], 1.5]))
    sp = MagneticSpider(surface=stove)
    assert sp.grip(p, n) < MagneticSpider().grip(p, n) == pytest.approx(sp.hold(0.0))         # 휜 면 < 평평한 면
    assert sp.grip(p, n) > sp.magnet_force_n
    assert MagneticSpider(surface=stove, rated_n=800).grip(p, n) < sp.magnet_force_n           # 정격 800 N 으로는 모자란다
    assert MagneticSpider(surface=stove, coat_m=100e-6).grip(p, n) < sp.magnet_force_n         # 두꺼운 도장 위도 안 된다


def test_spider_leg_ik_roundtrip():
    legs = SpiderLegs()
    sp = spider_on(SHELL, surface=CONE)
    feet, n = legs.stand(sp.pose, CONE)
    sole = legs.frames(sp.pose, legs.ik(sp.pose, feet, n))[:, 5] @ np.array([0, 0, -legs.ankle, 1.0])
    assert np.allclose(sole[:, :3], feet, atol=1e-9)
    assert np.allclose(legs.frames(sp.pose, legs.ik(sp.pose, feet, n))[:, 5, :3, 2], n, atol=1e-9)      # 발바닥이 면과 나란함
    with pytest.raises(ValueError):
        legs.ik(sp.pose, feet + sp.pose[:3, 0], n)                # 1 m 밖


@pytest.mark.parametrize("gap", [0.0, 0.02, -0.02])
def test_spider_walk_never_loses_grip(gap):
    """곡면 위를 0.5 m 걷는 내내 세 발 이상이 붙고 흡착 여유가 1 이상. 면이 계획과 ±20 mm 달라도 발이 찾아 딛는다."""
    sp = spider_on(SHELL, surface=CONE)
    real = ShellSurface(CONE.axis_xy, CONE.r0 + gap, CONE.z0, CONE.slope)
    goal = sp.approach_pose(SHELL.transformed(site_shift(SHELL, 0, 0, 0) + np.array([[0, 0, 0, -0.06], [0] * 4, [0, 0, 0, 0.5], [0] * 4])))
    gait = CrawlGait(sp.legs, CONE, sp.body_offset_m, sp.pose, feet=sp.legs.stand(sp.pose, real)[0])

    def contact(i, p):
        hit, n = real.project(p)
        return hit if np.dot(p - hit, n) <= 0 else None
    frames = list(gait.walk(goal, contact))
    assert min(on.sum() for _, _, on in frames) == 3
    for body, feet, on in frames[::30]:
        n = np.array([real.project(p)[1] for p in feet])
        assert sp.adhesion_check(body, feet[on], n[on])["ok"]
    off = goal[:3, 2] @ (frames[-1][0][:3, 3] - goal[:3, 3])
    assert off == pytest.approx(gap, abs=1e-3)                          # 몸통 높이도 실제 면을 따라간다
    assert np.linalg.norm(frames[-1][0][:3, 3] - goal[:3, 3] - off * goal[:3, 2]) < 1e-3


def test_spider_walk_stops_without_surface():
    sp = spider_on(WALL)
    gait = CrawlGait(sp.legs, sp.surface_at(WALL), sp.body_offset_m, sp.pose)
    goal = sp.pose.copy()
    goal[2, 3] += 0.3
    with pytest.raises(RuntimeError, match="닿지 않음"):
        list(gait.walk(goal, contact=lambda i, p: None))


def test_approach_pose_up_axis():
    seam = Seam(np.array([[0, -0.2, 1.5], [0, 0.2, 1.5]]), [1, 0, 0])
    sp = MagneticSpider()
    T = sp.approach_pose(seam)
    assert np.allclose(T[:3, 2], [1, 0, 0])           # 벽 법선이 몸통 위쪽
    assert T[0, 3] == pytest.approx(sp.body_offset_m)  # 벽 면에서 body_offset 만큼


@pytest.mark.parametrize("base_cls,seam_pts,normal", [
    (FixedBase, [[-0.1, 0, 0.4], [0.1, 0, 0.4]], [0, 0, 1]),
    (WheeledAMR, [[-0.1, 0, 0.4], [0.1, 0, 0.4]], [0, 0, 1]),
    (Quadruped, [[0, -0.1, -0.012], [0, 0.1, -0.012]], [0, 0, 1]),
    (MagneticSpider, [[0, -0.1, 1.5], [0, 0.1, 1.5]], [1, 0, 0]),
])
def test_workflow_end_to_end(wps, base_cls, seam_pts, normal):
    rng = np.random.default_rng(1)
    kw = {"floor_z": 0.30} if base_cls is FixedBase else {}
    base = base_cls(rng=rng, **kw)
    chain = load_chain()
    wps = replace(wps, passes=1, pass_range=None, root_gap_mm=None)
    seam = Seam(np.array(seam_pts, float), normal)
    wf = WeldWorkflow(wps, seam, base, KinematicExecutor(chain, Q_HOME, make_tracker(seam, wps, rng)),
                      WorkflowConfig(dt=0.2, pqr_currents=(0.0,), pqr_speeds=(1.0,)))
    res = wf.run()
    assert wf.state == State.DONE
    assert len(res) == 1 and res[0].inspection is not None
    assert res[0].inspection.path_rms_mm < 5.0


def test_unexpected_stop_is_recorded(wps):
    """로봇이 넘어지는 등 예상 밖의 예외도 까닭이 기록에 남고, 프로그램은 성공한 척하지 않는다."""
    class Falls(Quadruped):
        def move_to(self, *a, **k):
            raise RuntimeError("로봇개가 넘어짐")
    rng, seam = np.random.default_rng(1), Seam(np.array([[0, -0.1, -0.012], [0, 0.1, -0.012]], float), [0, 0, 1])
    wf = WeldWorkflow(wps, seam, Falls(rng=rng), KinematicExecutor(load_chain(), Q_HOME, make_tracker(seam, wps, rng)), WorkflowConfig(dt=0.2))
    with pytest.raises(RuntimeError, match="넘어짐"):
        wf.run()
    assert wf.state == State.ABORT and wf.rec.events[-1]["step"] == "ABORT" and "넘어짐" in wf.rec.events[-1]["reason"]


def test_groove_fill_conserves_area(wps):
    g = groove_of(wps)
    assert g == VGroove(12.0, 60.0) and groove_of(replace(wps, joint="fillet")) is None
    for area in (5.0, 30.0, g.area_mm2, g.area_mm2 + 10):
        lv = g.fill_level(area)
        inside = min(lv, g.depth_mm)
        assert g.width(inside) * inside / 2 + max(0, lv - g.depth_mm) * g.width(g.depth_mm) == pytest.approx(area)
    # 다음 패스는 앞 패스가 채운 높이에서 시작한다
    assert pass_levels(wps, 0)[0] == 0 and pass_levels(wps, 1)[0] == pytest.approx(pass_levels(wps, 0)[1])


def test_bead_length_ignores_weaving(wps):
    """비드 길이 = 용접선 길이 (지그재그로 잰 길이가 아님)."""
    seam = Seam(np.array([[0, 0, 0.4], [0.2, 0, 0.4]]), [0, 0, 1])
    _, poses = torch_trajectory(seam, wps, dt=0.05)
    arc = seam_points_from_poses(poses, wps)
    c = weave_centerline(arc, wps, 0.05)
    assert np.sum(np.linalg.norm(np.diff(arc, axis=0), axis=1)) > 0.3
    assert np.sum(np.linalg.norm(np.diff(c, axis=0), axis=1)) == pytest.approx(0.2, rel=0.08)      # 양 끝 반주기는 덜 깎인다
    seg = build_bead(arc, wps, dt=0.05).segments
    assert np.abs([s.direction[0] for s in seg[2:-2]]).min() > 0.9        # 지그재그 그대로면 0.3 안팎


def test_cooling_follows_heat_input():
    assert weld_temperature(0.1, 0.88) == pytest.approx(1790)          # 용융 상태
    assert weld_temperature(10, 1.2) > weld_temperature(10, 0.8)       # 입열이 크면 늦게 식는다
    hot, cold = glow_rgb([1790, 500])
    assert hot[0] == pytest.approx(1.0) and hot[0] > hot[1] > hot[2] and cold.max() < 0.01


@pytest.mark.parametrize("lat,nor,yaw", [(50, 50, 1), (-50, -50, -1), (50, -50, 0)])
def test_laser_corrects_bim_error(wps, lat, nor, yaw):
    """T3 완료 기준: BIM 이 ±50 mm 어긋나도 경로 RMS ≤ 1 mm 로 합격. 센서가 없으면 불합격."""
    plan = Seam(np.array([[-0.05, 0, 0.4], [0.05, 0, 0.4]]), [0, 0, 1])
    err = site_shift(plan, lat / 1000, nor / 1000, np.radians(yaw))
    def run(tracker):
        base = FixedBase(floor_z=0.30)
        wf = WeldWorkflow(wps, plan, base, KinematicExecutor(load_chain(), Q_HOME, tracker),
                          WorkflowConfig(dt=0.1, seed=1), site_error=err)
        return wf, wf.run()
    wf, res = run(make_tracker(plan.transformed(err), wps, np.random.default_rng(0)))
    assert wf.state == State.DONE and res[0].inspection.passed and res[0].inspection.path_rms_mm < 0.3
    assert run(None)[0].state == State.ABORT


def test_descent_does_not_jump_to_the_found_groove(wps):
    """홈이 도면에서 50 mm 옆에 있어도, 찾은 만큼을 첫 걸음에 한꺼번에 옮기지 않는다 (토치 속도 ≤ 하강 속도의 몇 배)."""
    plan = Seam(np.array([[-0.05, 0, 0.35], [0.05, 0, 0.35]]), [0, 0, 1])
    err = site_shift(plan, 0.05, 0.0, 0.0)
    ex = KinematicExecutor(load_chain(), Q_HOME, make_tracker(plan.transformed(err), wps, np.random.default_rng(0)))
    tip, move, drive = [], ex._move_line, ex.drive

    def watched(p0, p1, q, w, watch=None):
        if watch is None or tip:
            return move(p0, p1, q, w, watch)
        at = lambda: tip.append(ex.chain.fk(ex.joints())[:3, 3])                        # noqa: E731
        at()                                                                            # 첫 하강: 출발 자리부터 잰다
        ex.drive = lambda q, *a: (drive(q, *a), at())
        try:
            return move(p0, p1, q, w, watch)
        finally:
            ex.drive = drive
    ex._move_line = watched
    wf = WeldWorkflow(wps, plan, FixedBase(floor_z=0.30), ex, WorkflowConfig(dt=0.1, seed=1), site_error=err)
    wf.run()
    step = np.linalg.norm(np.diff(tip, axis=0), axis=1)
    assert len(step) > 20 and step.max() * 60 < 0.15, step.max() * 60


def test_laser_on_tightly_curved_seam():
    """반지름 4.6 m 열풍로의 원주 이음 0.5 m: 양 끝에서 면이 3도 기울어도 보정 오차가 작아야 한다."""
    from weldsim.site.targets import SiteTargets
    targets = SiteTargets()
    s = next(s for s in targets.site.seams if s.name == "HS0_H6_7")
    wps = load_wps(ROOT / "config" / "wps" / "2G.json")
    job = targets.job(s)
    wf = WeldWorkflow(wps, s.seam, job.base, job.make_executor(wps), WorkflowConfig(dt=0.1, max_segment_m=0.55), site_error=s.as_built)
    r = wf.run()[0]
    assert r.inspection.passed and r.inspection.path_rms_mm < 0.15


@pytest.mark.parametrize("base,surface", [("fixed", "floor"), ("quadruped", "rack"), ("spider", "wall"),
                                          ("spider", "ceiling")])
def test_laser_looks_ahead(wps, base, surface):
    """센서는 토치 **앞**을 봐야 한다 (뒤를 보면 방금 쌓은 비드를 재게 된다)."""
    from run_offline import make_base, make_seam
    seam, b, chain = make_seam(surface), make_base(base, np.random.default_rng(0)), load_chain()
    seg = WeldWorkflow(wps, seam, b, None)._segments()[0]
    Tb = b.arm_base(b.approach_pose(seg))
    M = LaserLine().mount(wps.ctwd_mm / 1000)
    _, poses = torch_trajectory(seg, wps, dt=2.0)
    q = Q_HOME
    for T in poses:
        q, ok, _ = chain.ik(np.linalg.inv(Tb) @ T, q, iters=300)
        tool = Tb @ chain.fk(q)
        S = tool @ M
        hit = S[:3, 3] + S[:3, 2] * 0.1
        ahead = seam_frame(seg, hit)[0] - seam_frame(seg, tool[:3, 3] + tool[:3, 2] * wps.ctwd_mm / 1000)[0]
        assert ok and 0.02 < ahead < 0.05


def test_no_groove_means_stop(wps):
    """레이저에 홈이 안 보이면 추측으로 용접하지 않는다."""
    plan = Seam(np.array([[-0.05, 0, 0.4], [0.05, 0, 0.4]]), [0, 0, 1])
    far = plan.transformed(site_shift(plan, lateral_m=0.5))
    rec_wf = WeldWorkflow(wps, plan, FixedBase(floor_z=0.30),
                          KinematicExecutor(load_chain(), Q_HOME, make_tracker(far, wps, np.random.default_rng(0))))
    assert rec_wf.run() == [] and rec_wf.state == State.ABORT
    assert "홈" in rec_wf.rec.events[-1]["reason"]


def test_take_roundtrip(wps, tmp_path):
    ex = KinematicExecutor(load_chain(), Q_HOME)
    tk = Take(grinder=lambda: 0.25)
    ex.on_frame.append(tk.add)
    seam = Seam(np.array([[-0.02, 0, 0.4], [0.02, 0, 0.4]]), [0, 0, 1])
    base = FixedBase(floor_z=0.30)
    base.pose = base.approach_pose(seam)
    t, poses = torch_trajectory(seam, wps, dt=0.2)
    arc, _ = ex.run(base, t, poses, wps, seam, arc_pass=1)
    tk.save(tmp_path / "a.npz", wps, seam, base="fixed")
    d = load_take(tmp_path / "a.npz")
    assert np.allclose(d["arc"][d["arc_pass"] == 1], arc) and set(d["arc_pass"]) == {-1, 1}
    assert len(d["grinder"]) == len(d["t"]) and set(d["grinder"]) == {0.25}
    assert d["wps"] == wps and d["meta"] == {"base": "fixed"} and np.allclose(d["seam"].points, seam.points)
    from weldsim.isaac.shots import moved                       # 통째로 옮겨도 팔과 용접선에서 본 아크는 그대로 (K-S8)
    T = site_shift(seam, 1.0, -2.0, np.radians(120))
    m = moved(d, T)
    near = lambda k: (np.linalg.inv(k["base"][-1]) @ np.r_[k["arc"][-1], 1], np.linalg.norm(k["arc"][-1] - k["seam"].points, axis=1))   # noqa: E731
    assert np.abs(m["arc"] - d["arc"]).max() > 1 and all(np.allclose(a, b) for a, b in zip(near(m), near(d)))


def test_repair_only_touches_the_defect(wps):
    """불합격이면 결함 앞뒤 15 mm 만 갈아내고 다시 용접한다. 나머지 비드는 그대로다."""
    plan = Seam(np.array([[-0.06, 0, 0.4], [0.06, 0, 0.4]]), [0, 0, 1])
    err = site_shift(plan, 0.02, -0.01, np.radians(1))
    real = plan.transformed(err)
    ex = KinematicExecutor(load_chain(), Q_HOME, make_tracker(real, wps, np.random.default_rng(0)))
    base = FixedBase(floor_z=0.30)
    wf = WeldWorkflow(wps, plan, base, ex, WorkflowConfig(), site_error=err)
    wf._move_base(plan)
    burr, torch, up = [], ex.chain, np.eye(4)

    def watch(t, q, b, arc, k):                                          # 그라인더 버 끝의 홈 바닥에서 높이, 홈 가운데에서 옆으로 [mm]
        up[2, 3] = -GRINDER_STROKE_M * (1 - ex.grinder_out)
        tip = (b @ torch.fk(q) @ grinder_mount(wps.ctwd_mm / 1000) @ up)[:3, 3]
        _, p, _, side = seam_frame(real, tip)
        burr.append((k, ex.grinder_out, np.dot(tip - p, real.surface_normal) * 1000, np.dot(tip - p, side) * 1000))
    ex.on_frame.append(watch)
    w = wf._weld(plan, wps)
    pore = real.sample(np.array([0.05]))[0][0]
    w.bead.defects = [Defect("porosity", pore, 4.0)]
    res = wf._inspect(plan, w)
    assert not res.passed and wf._repair_spans(plan, res) == [pytest.approx((0.035, 0.065), abs=1e-4)]
    cut = []
    ex.on_frame.append(lambda t, q, b, p, k: cut.append(p) if k == GRIND else None)
    before = [s.center for s in w.bead.segments]
    w2 = wf._repair(0, plan, w, res)
    s_cut = [seam_frame(real, p) for p in cut]
    assert min(f[0] for f in s_cut) > 0.034 and max(f[0] for f in s_cut) < 0.066
    side = [np.dot(p - f[1], f[3]) * 1000 for p, f in zip(cut, s_cut)]
    depth = [np.dot(p - f[1], [0, 0, 1]) * 1000 for p, f in zip(cut, s_cut)]
    assert np.abs(side).max() < 0.5 and min(depth) == pytest.approx(0, abs=0.5)          # 실제 홈 한가운데를 바닥까지
    kept = [s.center for s in w2.bead.segments]
    assert all(any(np.array_equal(c, k) for k in kept) for c in before if not 0.034 < seam_frame(real, c)[0] < 0.066)
    assert wf._inspect(plan, w2).path_max_mm < 1.0
    assert [e["step"] for e in wf.rec.events][-1 - wps.passes:] == ["GRIND"] + ["WELD"] * wps.passes
    k, out, h, off = np.array(burr).T
    assert h[k >= 0].min() > 12 + 5 and out[k >= 0].max() == 0           # 용접할 때는 그라인더가 판(12 mm) 위로 올라가 있다
    low = h < 12                                                         # 판 윗면 아래에 있는 것은 다 내려와서 홈 한가운데일 때뿐이다
    assert out[k == GRIND].min() == 1 and out[low].min() == 1 and np.abs(off[low]).max() < 0.5


@pytest.mark.parametrize("shift_mm,where", [(2, 0), (25, 0.5), (-25, 0.5)])
def test_repair_when_the_bead_is_shifted_along(wps, shift_mm, where):
    """비드가 이음 방향으로 밀려 있어도 (레이저로는 알 수 없다) 결함이 있는 바로 그 자리를 갈아내고 다시 용접한다."""
    plan = Seam(np.array([[-0.06, 0, 0.4], [0.06, 0, 0.4]]), [0, 0, 1])
    err = np.eye(4)
    err[0, 3] = shift_mm / 1000
    real = plan.transformed(err)
    ex = KinematicExecutor(load_chain(), Q_HOME, make_tracker(real, wps, np.random.default_rng(0)))
    wf = WeldWorkflow(wps, plan, FixedBase(floor_z=0.30), ex, WorkflowConfig(), site_error=err)
    wf._move_base(plan)
    w = wf._weld(plan, wps)
    last = [x for x in w.bead.segments if x.pass_index == 0]
    w.bead.defects = [Defect("lack_of_fusion", last[int(where * (len(last) - 1))].center.copy(), 1.0)]
    at = w.bead.defects[0].position
    w2 = wf._repair(0, plan, w, wf._inspect(plan, w))
    assert not any(d.kind == "lack_of_fusion" and np.linalg.norm(d.position - at) < 0.005 for d in w2.bead.defects)


def test_demo_step_follows_the_next_record():
    """기록은 일이 끝날 때 남는다 → 지금 하는 일은 다음 기록으로 안다."""
    from weldsim.hud import GRIND, activity
    ev = [{"step": "PQR", "sim_t": 1.0}, {"step": "MOVE_BASE", "sim_t": 5.0}, {"step": "QUALIFY", "sim_t": 10.0}, {"step": "SETTLE", "sim_t": 11.0},
          {"step": "WELD", "sim_t": 20.0, "pass_index": 0, "length_mm": 50.0},
          {"step": "INSPECT", "sim_t": 20.0, "passed": False, "reasons": ["기공"]},
          {"step": "GRIND", "sim_t": 30.0, "from_mm": 0.0, "to_mm": 30.0}, {"step": "WELD", "sim_t": 40.0, "pass_index": 0, "length_mm": 30.0},
          {"step": "REPAIR", "sim_t": 40.0, "passed": True, "rms_mm": 0.1}, {"step": "MOVE_BASE", "sim_t": 50.0}]
    at = [(0.5, -1, "WPS"), (3, -1, "이동"), (7, -1, "자격"), (12, -1, "용접"), (15, 0, "용접"), (21, -1, "검사"), (23, -1, "보수"),
          (25, GRIND, "보수"), (35, 0, "보수"), (41, -1, "기록"), (45, -1, "이동")]
    assert [activity(ev, t, k)["step"] for t, k, _ in at] == [s for *_, s in at]


def test_hud_shows_only_recorded_values():
    """화면 글자: 판정 → 그라인딩 → 재용접(패스 사이 포함) → 합격. 수치는 기록 값 그대로."""
    from weldsim.executor import GRIND
    from weldsim.hud import lines_at
    ev = [{"step": "SETTLE", "sim_t": 1.0},
          {"step": "WELD", "sim_t": 5.0, "pass_index": 0, "length_mm": 120.0},
          {"step": "INSPECT", "sim_t": 5.0, "passed": False, "reasons": ["기공 개수 8.3/m > 4.0/m"], "rms_mm": 0.3},
          {"step": "GRIND", "sim_t": 8.0, "from_mm": 12.6, "to_mm": 42.6},
          {"step": "WELD", "sim_t": 10.0, "pass_index": 0, "length_mm": 30.0},
          {"step": "WELD", "sim_t": 13.0, "pass_index": 1, "length_mm": 30.0},
          {"step": "REPAIR", "sim_t": 13.0, "passed": True, "reasons": [], "rms_mm": 0.361}]
    shown = [(lines_at(ev, t, p)["state"], lines_at(ev, t, p)["title"]) for t, p in
             [(0.5, -1), (3.0, 0), (6.0, -1), (7.0, GRIND), (7.5, -1), (9.0, 0), (11.0, -1), (12.0, 1), (13.5, -1)]]
    assert shown == [("move", "이동 · 정렬"), ("weld", "용접"), ("bad", "검사 불합격"), ("grind", "그라인딩"), ("grind", "그라인딩"),
                     ("weld", "재용접"), ("weld", "재용접"), ("weld", "재용접"), ("ok", "검사 합격")]
    assert lines_at(ev, 13.5, -1)["detail"] == "경로 RMS 0.36 mm"


def test_dog_model_is_consistent(tmp_path):
    """합친 URDF 의 질량·자세와, 발 관절각으로 몸통 자세를 되찾는 추정."""
    from weldsim.bases import dog_model as dog
    from weldsim.robot import URDF
    p = dog.build_urdf(tmp_path / "dog.urdf")
    assert dog.mass_kg(p) == pytest.approx(dog.mass_kg(dog.B2_URDF) + dog.mass_kg(URDF) + dog.MOUNT_PLATE[3], abs=1e-3)
    q = dog.stand_joints()
    feet = np.array([dog.leg_chain(n).fk(q[3 * i:3 * i + 3])[:3, 3] for i, n in enumerate(dog.LEGS)])
    assert np.allclose(feet[:, 2], 0.032 - dog.STAND_HEIGHT, atol=1e-3)        # 발 반지름 32 mm

    from weldsim.seam import rot_axis
    T0 = np.eye(4); T0[:3, 3] = [1.0, 2.0, 0.5]
    odo = dog.LegOdometry(T0, q)
    T = np.eye(4); T[:3, :3] = rot_axis(np.array([0.3, 1.0, 0.1]) / np.linalg.norm([0.3, 1, 0.1]), 0.01); T[:3, 3] = [1.004, 1.998, 0.497]
    q2 = dog.leg_ik((T0[:3, 3] + feet - T[:3, 3]) @ T[:3, :3], q)                # 발은 그대로 두고 몸통만 T 로
    assert np.allclose(odo.pose(q2), T, atol=1e-6)
    low = dog.leg_ik(feet + [0, 0, dog.STAND_HEIGHT - dog.WORK_HEIGHT], q)        # 낮춘 자세도 관절 한계 안
    assert np.all(np.abs(low - q) < 0.8)
    with pytest.raises(ValueError):
        dog.leg_ik(feet - [0, 0, 0.3], q)


@pytest.mark.parametrize("center_above_base,a0,a1,standoff,err_mm,pos", [
    (0.30, 90, 45, 0.35, 15.0, {"3G", "1G"}),        # 3시 → 1시 반
    (0.75, 180, 135, 0.45, 0.0, {"4G"}),             # 6시 → 4시 반 (위보기)
])
def test_pipe_girth_seam(center_above_base, a0, a1, standoff, err_mm, pos):
    """배관 원주 이음: 법선이 계속 바뀌어도 레이저가 앞을 보며 홈을 따라간다 (팔이 닿는 45도 구간)."""
    wps = load_wps(ROOT / "config" / "wps" / "5G.json")
    seam = pipe_seam([0, 0, 0.62], [1, 0, 0], 0.20, *np.radians([a0, a1]))
    s = np.linspace(0, seam.length, 9)
    assert {position_of(n, t) for n, t in zip(seam.normal(s), seam.sample(s)[1])} == pos
    E = np.eye(4)
    E[:3, 3] = np.array([1, -0.8, 0.6]) * err_mm / 1000
    tracker = make_tracker(seam.transformed(E), wps, np.random.default_rng(0))
    wf = WeldWorkflow(wps, seam, FixedBase(floor_z=0.62 - center_above_base), KinematicExecutor(load_chain(), Q_HOME, tracker),
                      WorkflowConfig(dt=0.05, max_segment_m=1.0, standoff_m=standoff), site_error=E)
    res = wf.run()
    assert wf.state == State.DONE and res[0].inspection.passed
    assert res[0].inspection.path_rms_mm < 0.4


@pytest.mark.parametrize("shift_mm,yaw_deg", [((0, 0, 0), 0.0), ((-9, 20, -12), 0.4), ((6, -20, 8), -0.4)])
def test_column_corner_is_found_wherever_it_is(shift_mm, yaw_deg):
    """기둥 이음의 모서리 구간: 면을 따라 20 mm 밀려 있어도(평평한 면만 봐서는 모른다) 모서리를 보는 순간 알아채고, 토치는 홈에서 벗어나지 않는다."""
    wps, seam = load_wps(ROOT / "config" / "wps" / "2G.json"), run_offline.make_seam("column")
    part, E = seam.part(0, seam.length / 4), np.eye(4)
    a = np.radians(yaw_deg)
    E[:2, :2], E[:3, 3] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.array(shift_mm) / 1000
    tracker = make_tracker(seam.transformed(E), wps, np.random.default_rng(0), run_offline.LEAN["column"])
    roll, b = np.eye(4), -np.radians(LaserLine.bracket_deg)               # 레이저가 앞을 보게 돌린 토치 (실행기의 _aim)
    roll[:2, :2] = [[np.cos(b), -np.sin(b)], [np.sin(b), np.cos(b)]]
    _, poses = torch_trajectory(part, wps, 0.1)
    ctwd, real = wps.ctwd_mm / 1000, part.transformed(E)
    look = lambda T: tracker.observe(T @ roll, T @ roll, part, ctwd)      # noqa: E731
    above = poses[0].copy(); above[:3, 3] += 0.08 * part.normal(0.0)
    for u in np.linspace(0, 1, 60):
        T = above.copy(); T[:3, 3] += u * (poses[0] - above)[:3, 3]
        look(tracker.correct(T, part, ctwd))
    tracker.pacing, at, tips = True, [], []
    for i, P in enumerate(poses):
        T, shake = tracker.correct(P, part, ctwd), np.eye(4)
        shake[:3, 3] = 0.0003 * np.sin(0.1 * i * np.array([3.1, 4.3, 5.7]))      # 로봇이 모르는 0.3 mm 흔들림 (멈춘 바퀴 로봇과 팔의 떨림)
        tracker.observe(shake @ T @ roll, T @ roll, part, ctwd)           # 못 찾으면 SeamNotFound
        tips.append(T[:3, 3] + T[:3, 2] * ctwd)
        at.append(seam_frame(real.whole, tips[-1])[0])
    across = []
    for Q in (np.array(tips), seam_points_from_poses(E @ poses, wps)):
        q, lat, n = _nearest(real.whole, Q)
        across.append([np.einsum("ij,ij->i", Q - q, v) * 1000 for v in (lat, n)])
    err = np.linalg.norm(np.subtract(*across), axis=0)
    assert tracker.misses == 0 and err.max() < 1.0 and np.sqrt(np.mean(err ** 2)) < 0.4
    L = real.whole.length
    step = (np.diff(at) + L / 2) % L - L / 2
    plan = wps.travel_speed_mm_s / 1000 * 0.1
    assert step.min() > 0.5 * plan and step.max() < 1.5 * plan             # 되돌아가거나 건너뛰지 않는다
    assert abs(seam_frame(real.whole, tips[-1])[0] - seam_frame(real.whole, real.points[-1])[0]) < 0.003      # 끝날 때는 제자리를 따라잡았다


def test_no_gap_between_column_segments():
    """구간이 만나는 끝이 비면 불합격이고 그 자리가 보수 범위가 된다. 면을 따라 20 mm 밀린 기둥에서도 모서리를 먼저 보고 켜서 틈이 없다."""
    wps, seam = load_wps(ROOT / "config" / "wps" / "2G.json"), run_offline.make_seam("column")
    seg = seam.part(3 * seam.length / 4, seam.length)
    rng, E = np.random.default_rng(0), np.eye(4)
    E[:3, 3] = [-0.009, 0.020, -0.012]
    wf = WeldWorkflow(wps, seg, run_offline.make_base("amr", rng, "column"),
                      KinematicExecutor(load_chain(), run_offline.HOME["column"], make_tracker(seam.transformed(E), wps, rng, run_offline.LEAN["column"])),
                      run_offline.CONFIG["column"](seed=0), site_error=E)
    (r,) = wf.run()
    assert r.inspection.passed and not any("미용접" in x for e in wf.rec.events for x in e.get("reasons", []))
    start = seg.transformed(E).points[0]
    w = SegmentWeld(Bead([b for b in r.bead.segments if b.pass_index or np.linalg.norm(b.center - start) > 0.020]), np.zeros(1), np.zeros(1), {})
    res = wf._inspect(seg, w)
    assert not res.passed and "1층 미용접" in res.reasons[0]
    (a, b), = wf._repair_spans(seg, res)
    assert a == 0.0 and 0.020 < b < 0.050


def test_amr_goes_around_the_column():
    """기둥 둘레의 네 자리를 도는 동안 로봇 중심은 기둥에서 정한 거리를 지키고, 늘 기둥을 마주 본다. 옆으로 돌기 전에 먼저 똑바로 물러난다."""
    seam, base = run_offline.make_seam("column"), run_offline.make_base("amr", np.random.default_rng(0), "column")
    for k in range(4):
        goal = base.approach_pose(seam.part(k * seam.length / 4, (k + 1) * seam.length / 4), run_offline.CONFIG["column"]().standoff_m)
        back = base.route(base.pose, goal)[0][:2, 3] - base.pose[:2, 3]
        assert k == 0 or back @ base.pose[:2, 0] < -0.999 * np.linalg.norm(back)
        path = base.move_to(goal)
        xy = np.array([p[:2, 3] for p in path])
        assert np.linalg.norm(xy, axis=1).min() > base.around.keep_m - 1e-6
        facing = [-p[:2, 0] @ p[:2, 3] / np.linalg.norm(p[:2, 3]) for p in path]
        assert k == 0 or min(facing) > np.cos(np.radians(6))
        assert np.allclose(base.pose, goal)


def test_arm_never_touches_the_column():
    """기둥 앞까지 팔을 접고 와서, 모서리 하나를 끝에서 끝까지 훑고, 다음 자리로 옮길 때까지 팔 겉면이 기둥에도, AMR 덮개와 집진기에도 닿지 않는다."""
    from weldsim.clearance import ArmBody
    from weldsim.robot import URDF
    wps, seam = load_wps(ROOT / "config" / "wps" / "2G.json"), run_offline.make_seam("column")
    base, body, near = run_offline.make_base("amr", np.random.default_rng(1), "column"), ArmBody(load_chain(), URDF), []
    ex = KinematicExecutor(load_chain(), run_offline.HOME["column"], make_tracker(seam, wps, np.random.default_rng(0), run_offline.LEAN["column"]))

    def watch(t, q, arm, arc, arc_pass):
        for torch in (False, True):
            near.append((torch, base.gap(body.points(q, torch), arm)))
    ex.on_frame.append(watch)
    for k in (0, 1):
        seg = seam.part(k * seam.length / 4, (k + 1) * seam.length / 4)
        ex.stow(base, wps)
        base.move_to(base.approach_pose(seg, run_offline.CONFIG["column"]().standoff_m))
        ex.run(base, *torch_trajectory(seg, wps, 0.5), wps, seg)
    assert min(d for torch, d in near if not torch) > 0.05                # 팔
    q = np.array([0.0, -1.8, 1.5, 0.0, 1.7, 0.0])                         # 받침대가 없으면 이 자세의 팔꿈치가 덮개에 바짝 붙는다
    assert WheeledAMR().gap(body.points(q), np.eye(4)) < 0.03 < WheeledAMR(riser_m=run_offline.RISER_M).gap(body.points(q), np.eye(4))
    assert min(d for torch, d in near if torch) > 0.0                     # 토치 (용접할 때는 원래 모재에 바짝 붙는다)

    home = KinematicExecutor(load_chain(), Q_HOME, None)                  # 보통 자세로는 시작할 수 없다: 팔이 이미 기둥 속이다
    home.base = base
    with pytest.raises(RuntimeError, match="기둥"):
        home._move_joints(Q_HOME + 0.1, wps)


def test_learned_policy_only_shadows():
    """학습 정책(base-v1)은 답만 낸다: 붙여도 토치 경로가 그대로고, 그 답은 실제 홈에서 0.5 mm 안이다."""
    from weldsim.seam_policy import Shadow

    wps, seam = load_wps(ROOT / "config" / "wps" / "1G.json"), Seam(np.array([[-0.1, 0.0, 0.40], [0.1, 0.0, 0.40]]), [0, 0, 1])
    real = site_shift(seam, 0.02, -0.01, np.radians(1.0))
    times, poses = torch_trajectory(seam, wps, 0.05)
    arcs = []
    for watch in (False, True):
        ex = KinematicExecutor(load_chain(), Q_HOME, make_tracker(seam.transformed(real), wps, np.random.default_rng(3)))
        shadow = Shadow(ex) if watch else None
        base = FixedBase(floor_z=0.30, rng=np.random.default_rng(3))
        base.move_to(base.approach_pose(seam))
        arcs.append(ex.run(base, times, poses, wps, arc_pass=0, seam=seam)[0])
    assert np.array_equal(*arcs)
    want = (real @ np.c_[seam_points_from_poses(poses, wps), np.ones(len(poses))].T).T[:, :3]
    off = np.linalg.norm(shadow.paths(seam, wps, 0.05)["policy"] - want, axis=1) * 1000
    assert off.max() < 0.5, off.max()                                   # 빈 칸이 하나라도 남으면 정책은 5 mm 까지 튄다


def test_learned_policy_drives_only_the_dog_and_only_near_the_tracker():
    """정책이 토치를 모는 것은 로봇개뿐이고(DECISIONS 예외), 추적기에서 0.3 mm 넘게 벗어난 답은 버린다."""
    from weldsim.seam_policy import Guide

    wps, seam = load_wps(ROOT / "config" / "wps" / "1G.json"), Seam(np.array([[7.9, 0.0, 5.75], [8.1, 0.0, 5.75]]), [0, 0, 1])
    times, poses = torch_trajectory(seam, wps, 1 / 60)

    def weld(base, policy=None):
        ex = KinematicExecutor(load_chain(), Q_HOME, make_tracker(seam, wps, np.random.default_rng(3)))
        base.move_to(base.approach_pose(seam))
        if policy is not None:
            ex.guide = Guide(ex.tracker, None if policy == "base-v1" else policy)
        return ex.run(base, times, poses, wps, arc_pass=0, seam=seam)

    dog = lambda: Quadruped(floor_z=5.762, rng=np.random.default_rng(3))          # noqa: E731
    with pytest.raises(ValueError, match="quadruped"):
        weld(FixedBase(floor_z=5.65, rng=np.random.default_rng(3)), policy="base-v1")
    good = weld(dog(), policy="base-v1")[1]
    assert good["guide"] == "base-v1" and good["policy_fallback_ratio"] < 1.0

    class Wild:                                                                    # 5 mm 까지 튀는 정책
        sha256 = "0" * 64

        def __call__(self, *a):
            return np.array([-5.0, -5.0])
    arc, info = weld(dog(), policy=Wild())
    assert info["policy_fallback_ratio"] == 1.0 and np.array_equal(arc, weld(dog())[0])           # 추적기만 쓴 것과 똑같다


def test_bead_check_learns_only_from_good_beads(wps):
    """정상 비드만 배운 검사 AI: 표면의 언더컷·기공은 찾고, 정상은 건드리지 않고, 속에 있는 결함은 못 찾는다."""
    from weldsim.bead_check import Bank, scan

    rng, seam, last = np.random.default_rng(0), Seam(np.array([[0, 0, 0], [0.2, 0, 0.0]]), [0, 0, 1]), wps.passes - 1

    def bead(*defects):
        x = np.arange(0, 0.2, wps.travel_speed_mm_s * 0.05 / 1000)
        side = rng.uniform(-3e-4, 3e-4) + 2e-4 * np.sin(x * 40 + rng.uniform(0, 6))
        arc = np.column_stack([x, side, np.full_like(x, pass_levels(wps, last)[0] / 1000)])
        return Bead(build_bead(arc, replace(wps, weaving=WeavingSpec("none", 0, 0, 0)), last).segments, list(defects))
    look = lambda *d: scan(bead(*d), seam, wps, rng)                                     # noqa: E731
    bank = Bank([look()[1] for _ in range(8)], [look()[1] for _ in range(4)])
    up = pass_levels(wps, last)[0] / 1000
    assert not any(bank.spots(*look()) for _ in range(5))
    for kind, size in (("undercut", 0.8), ("porosity", 2.0)):
        spots = bank.spots(*look(Defect(kind, np.array([0.1, 0, up]), size)))
        assert any(a - 3 <= 100 <= b + 3 for a, b, _ in spots), (kind, spots)
    for buried in (Defect("lack_of_fusion", np.array([0.1, 0, up]), 4.0), Defect("porosity", np.array([0.1, 0, 0.0]), 2.0)):
        assert not bank.spots(*look(buried))


def test_dog_unstick_only_when_frozen():
    """정상 걸음의 명령은 그대로 두고, 굳었을 때만 잠깐 명령을 바꾸며, 횟수를 넘기면 멈춘다."""
    from weldsim.bases.dog_model import Unstick
    go, slow = np.array([0.45, 0.0, 0.0]), np.array([0.05, 0.0, 0.0])
    u = Unstick()
    assert all(u(np.array([0.14 * k / 60, 0.0]), go) is go for k in range(600))      # 실측 최저 속도 0.14 m/s
    assert all(u(np.array([1.4, 0.0]), slow) is slow for _ in range(600)) and u.count == 0   # 목표 앞에서 살살 움직일 때
    out = [u(np.array([1.4, 0.0]), go) for _ in range(u.FRAMES + u.REST + 1)]
    assert u.count == 1 and sum(o is not go for o in out) == u.REST and out[-1] is go
    with pytest.raises(RuntimeError):
        for _ in range(5000):
            u(np.array([1.4, 0.0]), go)


def test_stripe_camera_finds_the_groove_without_arc():
    """줄 레이저 카메라: 화소 ↔ 점이 서로 되돌아오고, 아크가 없는 영상에서는 비스듬히(±32도) 봐도 홈 중심을 찾는다."""
    pytest.importorskip("cv2")
    from weldsim import sensor, stripe
    from weldsim.sensor import find_groove
    p = np.random.default_rng(0).uniform([-20, 80], [20, 115], (50, 2))
    assert np.allclose(stripe.Camera.point(*stripe.Camera.pixel(*p.T)), p, atol=1e-9)
    err = []
    for seed in range(40):
        image, _, center, wide = stripe.sample(np.random.default_rng(seed), level=0.0)
        c = find_groove(stripe.points(stripe.ridges(image)), stripe.GROOVE, np.random.default_rng(0), wide)
        err.append(np.nan if c is None else abs(c[0] - center[0]))
    limit = sensor.WIDTH_TOL * stripe.GROOVE.width(stripe.GROOVE.depth_mm) / 2             # 한쪽 모서리만 어긋났을 때 폭 검사가 허락하는 최대 오차 (0.55 mm)
    assert np.isfinite(err).sum() >= 32 and np.nanmedian(err) < 0.1 and np.nanmax(err) < limit, np.round(err, 2)        # 줄이 홈에서 끊긴 몇 장은 못 찾는 것이 맞다


def test_camera_eye_steers_the_torch_under_arc_light():
    """카메라로 읽은 줄이 토치를 몬다: 아크가 켜진 동안만 영상을 쓰고, 줄이 안 보이면 멈춘다. 무엇으로 읽었는지 기록에 남는다."""
    pytest.importorskip("cv2")
    from weldsim.sensor import SeamNotFound
    from weldsim.stripe import Eye, ridges
    wps, seam = load_wps(ROOT / "config" / "wps" / "1G.json"), Seam(np.array([[-0.05, 0, 0.4], [0.05, 0, 0.4]]), [0, 0, 1])
    err = site_shift(seam, 0.02, -0.01, np.radians(1.0))
    times, poses = torch_trajectory(seam, wps, 0.1)

    def weld(reader):
        ex, base = KinematicExecutor(load_chain(), Q_HOME, make_tracker(seam.transformed(err), wps, np.random.default_rng(0))), FixedBase(floor_z=0.30)
        ex.tracker.sensor = eye = Eye(0.5, reader)
        ex.on_frame.append(eye.watch)
        base.move_to(base.approach_pose(seam))
        arc, info = ex.run(base, times, poses, wps, arc_pass=0, seam=seam)
        want = (err @ np.c_[seam_points_from_poses(poses, wps), np.ones(len(poses))].T).T[:, :3]
        return np.linalg.norm(arc - want, axis=1) * 1000, info, eye
    off, info, eye = weld(ridges)
    assert np.sqrt(np.mean(off ** 2)) < 0.3 and (info["eye"], info["arc_level"]) == ("ridges", 0.5) and not eye.arc_on
    with pytest.raises(SeamNotFound, match="놓침"):
        weld(lambda image: np.full(len(image), np.nan))


def test_broken_stripe_is_refused_not_misread():
    """줄이 홈 경사면에서 끊기면 엉뚱한 선을 경사면으로 잡는다 → 잰 각이 도면과 크게 다르거나, 폭이 잰 각의 홈과 다르므로 '못 찾음'이어야 한다."""
    from weldsim import sensor, stripe
    wrong = {0.08: 0, 9.0: 0}
    for seed in range(600):
        rng = np.random.default_rng(seed)
        world, S, center, wide = stripe.scene(rng)
        prof = sensor.LaserLine(rng=rng).read(world, S)
        edge = center[0] + rng.choice((-1, 1)) * rng.uniform(1, 8)
        prof = prof[np.abs(prof[:, 0] - edge) > 3.0]
        for tol in wrong:                                                   # 9.0: 폭 검사와 잰 각 검사를 모두 끈 것
            old = sensor.WIDTH_TOL, sensor.ANGLE_TOL_DEG
            sensor.WIDTH_TOL, sensor.ANGLE_TOL_DEG = (tol, old[1]) if tol < 1 else (tol, 180.0)
            try:
                c = sensor.find_groove(prof, stripe.GROOVE, np.random.default_rng(0), wide)
            finally:
                sensor.WIDTH_TOL, sensor.ANGLE_TOL_DEG = old
            wrong[tol] += c is not None and abs(c[0] - center[0]) > 1.0
    assert wrong[9.0] >= 8 and wrong[0.08] <= wrong[9.0] // 10, wrong


def test_defect_eye_is_judged_by_place_and_kind():
    """결함 자리를 짚으면 찾은 것, 종류까지 맞으면 right, 아무것도 없는 곳을 짚으면 잘못 알린 것."""
    pytest.importorskip("cv2")
    from weldsim.bead_check import dent
    from weldsim.defect_eye import judge, mask
    assert dent("porosity", 2.0, 0.0, 0.0) == 1.0 and dent("porosity", 2.0, 1.1, 0.0) == 0.0      # 지름 2 mm 반구
    box = lambda x, y: [[x, y], [x + 12, y], [x + 12, y + 8], [x, y + 8]]                          # noqa: E731
    real = [{"kind": "porosity", "size_mm": 1.0, "outline": box(40, 40)}, {"kind": "undercut", "size_mm": 1.0, "outline": box(120, 40)}]
    said = [real[0], {"kind": "porosity", "outline": box(120, 40)}, {"kind": "porosity", "outline": box(40, 120)}]
    prob = mask(said, (160, 200)).astype(float)
    assert judge(prob, real, 0.5) == ([True, True], [True, False], 1)
    assert judge(0 * prob, real, 0.5) == ([False, False], [False, False], 0)


def test_vacuum_foot_steps_aside_when_it_leaks():
    """진공발: 패드가 떠 있으면 힘이 0. 진공이 안 차는 자리에서는 옆으로 옮겨 딛고, 어디에서도 안 차면 멈춘다."""
    sp = VacuumSpider()
    sp.move_to(sp.approach_pose(WALL, WorkflowConfig.standoff_m))
    assert sp.hold(0.001) == sp.magnet_force_n and sp.hold(0.004) == 0.0 and sp.feasibility(WALL) == []
    feet, n = sp.legs.stand(sp.pose, sp.surface_at(WALL))
    leak = [sp.adhesion_check(sp.pose, np.delete(feet, i, 0), np.delete(n, i, 0), "weld")["ok"] for i in range(4)]
    assert all(leak)                                                    # 용접 중 한 발이 새도 셋으로 버틴다
    sp.pose = sp.approach_pose(WALL, WorkflowConfig.standoff_m - 0.06)
    assert "거리 부족" in blocking(sp.feasibility(WALL))[-1]             # 패드가 홈에 가까우면 팔을 움직이기 전에 멈춘다
    sp.pose = sp.approach_pose(WALL)

    goal = sp.pose.copy()
    goal[:3, 3] += 0.28 * sp.pose[:3, 1]
    y0 = feet[:, 1].min() - 0.05                                        # 걷는 길을 가로지르는 홈 하나
    gait = CrawlGait(sp.legs, sp.surface_at(WALL), sp.body_offset_m, sp.pose)
    over = lambda i: abs(gait.feet[i, 1] - y0) < sp.legs.pad_radius      # noqa: E731
    for body, f, on in gait.walk(goal, sealed=lambda i: not over(i)):
        assert on.sum() >= 3 and sp.adhesion_check(body, f[on], n[on])["ok"]
    assert gait.retries and not any(over(i) for i in range(4))
    assert np.allclose(gait.body, goal, atol=1e-6)
    with pytest.raises(RuntimeError, match="붙지 않음"):
        list(CrawlGait(sp.legs, sp.surface_at(WALL), sp.body_offset_m, sp.pose).walk(goal, sealed=lambda i: False))


def test_fume_hose_keeps_its_length_and_suction_clears_the_smoke():
    """화면용 호스: 양 끝과 고리에 붙어 있고, 늘어나거나 상자를 뚫지 않는다. 연기: 흡입을 켜면 토치 둘레에 남는 덩이가 준다."""
    from weldsim.fume import Hose, Plume
    box, hose = (np.eye(4), np.array([0.1, 0.3, 0.1])), Hose(1.0, 0.8)
    start, clip, end = np.array([-0.35, 0, 0.3]), np.array([0.35, 0, 0.45]), np.array([0.6, 0, 0.0])
    line = hose.settle((start, np.array([1.0, 0, 0])), clip, (end, np.array([0, 0.5, 0.87])), np.array([[9.0, 9, 9]]), [box])
    assert np.allclose(line[[0, hose.k, -1]], [start, clip, end])
    assert abs(np.linalg.norm(np.diff(line, axis=0), axis=1).sum() - 1.8) < 0.04
    assert (np.abs(line) - box[1]).max(axis=1).min() > 0.5 * hose.R
    left = []
    for mouth in (None, np.array([0, 0, 0.05])):
        smoke = Plume()
        for _ in range(240):
            smoke.step(1 / 60, np.zeros(3), mouth)
        left.append(len(smoke.p))
    assert left[1] < 0.3 * left[0] and smoke.caught


def test_scan_paint_ignores_what_passed_behind_the_camera():
    """카메라가 비드 위를 지나가면 앞부분은 카메라 뒤로 들어간다. 그 자리를 그리면 화면 전체가 물든다 (H-R2 에서 있었던 일)."""
    from types import SimpleNamespace as NS
    from weldsim import hud
    from weldsim.isaac.camera import FilmCamera
    look = np.eye(4)                                             # 카메라는 -z 를 본다. 비드는 카메라 뒤 0.1 m 에서 앞 0.15 m 까지, 5 cm 아래
    cam = NS(_op=NS(Get=lambda: look.T), cam=NS(GetFocalLengthAttr=lambda: NS(Get=lambda: 30.0)), res=(1920, 1080))
    z = np.linspace(0.10, -0.15, 251)
    edge = np.stack([FilmCamera.project(cam, np.column_stack([np.full_like(z, x), np.full_like(z, -0.05), z])) for x in (-0.007, 0.007)], 1)
    assert np.isnan(edge[:100]).all() and np.isfinite(edge[120:]).all()
    img = np.full((1080, 1920, 3), 60, np.uint8)
    out = hud.scan_paint(img, edge, np.zeros(len(z)), 0.35, 1.0)
    assert (out[:540] == 60).all() and (out[540:] != 60).any()   # 지평선 위에는 아무것도 칠하지 않는다


def test_magnet_sizing_finds_the_force_where_margin_is_one():
    """자석 크기 계산 (scripts/magnet_sizing.py): 찾은 힘에서 여유가 1, 조금 모자라면 불합격. 벽에서는 걷는 동안의 미끄러짐이 정한다."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import magnet_sizing as M
    seam, surface = M.CASES["벽"]
    f, why = M.need(seam, surface)
    assert why == "보행(한 발 뗌) 미끄러짐" and 600 < f < 800
    assert all(v["ok"] for v in M.margins(seam, surface, f * 1.01)[0].values())
    assert not all(v["ok"] for v in M.margins(seam, surface, f * 0.97)[0].values())
    assert M.keep_ratio(*M.CASES["열풍로 R4.6"], 20) < M.keep_ratio(seam, surface, 20) < 1.0
