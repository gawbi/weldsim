"""틈(루트 간격)에 맞춘 다층 용접."""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import run_offline  # noqa: E402
from weldsim import fill  # noqa: E402
from weldsim.bases import FixedBase  # noqa: E402
from weldsim.bead import CAP_MM, pass_area, pass_levels, pass_motion  # noqa: E402
from weldsim.executor import KinematicExecutor  # noqa: E402
from weldsim.groove import VGroove, groove_of  # noqa: E402
from weldsim.robot import Q_HOME, load_chain  # noqa: E402
from weldsim.seam import Seam, torch_trajectory, travel  # noqa: E402
from weldsim.sensor import GrooveWorld, LaserLine, find_groove, make_tracker  # noqa: E402
from weldsim.workflow import State, WeldWorkflow, WorkflowConfig  # noqa: E402
from weldsim.wps import load_wps  # noqa: E402


@pytest.fixture
def wps():
    return load_wps(ROOT / "config" / "wps" / "1G.json")


def test_every_wps_allows_the_drawing_gap():
    for p in sorted((ROOT / "config" / "wps").glob("*.json")):
        w = load_wps(p)
        assert w.validate() == [] and fill.plan(w, [[0.0, 500.0], [0.0, 0.0]]).passes == w.passes, p.name


@pytest.mark.parametrize("gap", [(0, 0), (3, 3), (8, 8), (0, 8)])
def test_plan_fills_the_groove_within_the_wps(wps, gap):
    job = fill.plan(wps, [[0.0, 500.0], list(map(float, gap))])
    s = np.linspace(0, 500, 11)
    assert np.allclose(pass_levels(job, job.passes - 1, s)[1], 12.0 + CAP_MM)                 # 어디서나 같은 높이까지
    laid = 0.0
    for p in range(job.passes):
        v = pass_motion(job, p, s)[0]
        a, b = pass_area(job, p, s)
        assert np.allclose(a, laid) and np.allclose(v * (b - a), wps.deposition_area_mm2() * wps.travel_speed_mm_s)      # 송급한 만큼만 쌓인다
        heat = wps.heat_input() * wps.travel_speed_mm_s / v
        assert heat.min() >= wps.heat_input_kj_mm.lo and heat.max() <= wps.heat_input_kj_mm.hi
        laid = b
    assert np.allclose(laid, groove_of(job, s).area_mm2 + CAP_MM * groove_of(job, s).width(12.0))


def test_wide_gap_stops_instead_of_guessing(wps):
    with pytest.raises(fill.CannotFill, match="허용범위"):
        fill.plan(wps, [[0.0, 500.0], [2.0, 9.0]])
    with pytest.raises(fill.CannotFill, match="재지 못한"):
        fill.profile(np.r_[np.arange(0, 200.0), np.arange(300, 500.0)], np.ones(400), 500.0)
    with pytest.raises(fill.CannotFill, match="채울 수 없음"):
        fill.plan(replace(wps, pass_range=replace(wps.pass_range, hi=3)), [[0.0, 500.0], [0.0, 8.0]])


def test_torch_slows_down_where_the_gap_is_wide(wps):
    job = fill.plan(wps, [[0.0, 200.0], [0.0, 6.0]])
    t, s, _ = travel(0.2, job, 0.05, 0)
    v = np.diff(s) * 1000 / 0.05
    assert v[5] > 1.4 * v[-5] and s[-1] == pytest.approx(0.2, abs=5e-4)
    again = travel(0.1, job, 0.05, 0, start_mm=100.0)                                          # 뒤쪽 절반만 다시 용접해도 그 자리의 속도다
    assert np.diff(again[1])[0] * 1000 / 0.05 == pytest.approx(np.interp(0.1, s[1:], v), rel=0.01)
    _, poses = torch_trajectory(Seam(np.array([[0, 0, 0.0], [0.2, 0, 0]]), [0, 0, 1]), job, 0.05, pass_index=1)
    assert len(poses) == len(travel(0.2, job, 0.05, 1)[0])


@pytest.mark.parametrize("gap", [0.0, 4.0, 8.0])
@pytest.mark.parametrize("left", [12.0, 6.0, 3.0, 1.3])
def test_laser_measures_the_gap_even_when_almost_full(gap, left):
    g, ls, S = VGroove(12, 60, gap), LaserLine(), np.eye(4)
    w = GrooveWorld(Seam(np.array([[-0.5, 0, 0], [0.5, 0, 0]]), [0, 0, 1]), g)
    w.level_mm = 12 - left
    S[:3, :3], S[2, 3] = np.diag([1.0, -1.0, -1.0]), 0.1
    got = [find_groove(ls.read(w, S), g, ls.rng) for _ in range(100)]
    ok = np.array([c for c in got if c is not None])
    assert len(ok) > 90 and np.abs(ok[:, 0]).max() < 0.2 and np.median(ok[:, 2]) == pytest.approx(gap, abs=0.12)
    if left > 5:                                                        # 아직 재지 않은 홈: 틈을 모르고도 같은 값을 읽는다
        fresh = [find_groove(ls.read(w, S), VGroove(12, 60), ls.rng, more_gap=11.0) for _ in range(30)]
        assert np.median([c[2] for c in fresh if c is not None]) == pytest.approx(gap, abs=0.15)


def test_physics_laser_sees_the_laid_bead():
    """물리 씬에는 빈 홈만 있다. 거기에 쌓은 양을 얹으면 오프라인 레이저가 보는 것과 같아야 한다."""
    from weldsim.isaac.arm_driver import PhysxWorld
    seam, groove, gap = Seam(np.array([[-0.5, 0, 0], [0.5, 0, 0]]), [0, 0, 1]), VGroove(12, 60), lambda s: 3.0 + 2 * s
    want, seen = (cls(seam, groove, gap) for cls in (GrooveWorld, PhysxWorld))
    seen._rays = GrooveWorld(seam, groove, gap).cast                        # 빈 홈
    S = np.eye(4)
    S[:3, :3], S[:3, 3] = np.diag([1.0, -1.0, -1.0]), (0.1, 0.003, 0.1)
    for laid in (0.0, 30.0, 90.0):
        for w in (want, seen):
            w.laid, w.melt_yield = (lambda p: laid), 0.85
        a, b = (LaserLine(noise_mm=0.0, dropout=0.0, outlier=0.0).read(w, S) for w in (want, seen))
        assert a.shape == b.shape and np.abs(a - b).max() < 1e-6
    assert seen.sees_bead


def test_screen_tells_the_second_look(wps):
    """마지막 층 앞에서 다시 재고 계획을 바꾸는 동안의 화면 글자, 그리고 그림의 비드 높이가 쌓은 양과 같은가."""
    from weldsim.bead import laid_levels
    from weldsim.hud import lines_at
    job = fill.plan(wps, [[0.0, 300.0], [4.0, 4.0]])
    short = laid_levels(job, job.passes - 2, 150.0, 0.85)[1]
    new = fill.replan(job, [[0.0, 300.0], [float(short)] * 2])
    assert pass_levels(job, job.passes - 2, 150.0)[1] - short > 0.5 and laid_levels(new, new.passes - 1, 150.0, 0.85)[1] > 12.0
    ev = [{"step": "SETTLE", "sim_t": 0}, {"step": "FILL_PLAN", "sim_t": 1, "passes": job.passes, "gap_min_mm": 4.0, "gap_max_mm": 4.0},
          {"step": "WELD", "sim_t": 2, "pass_index": 2, "length_mm": 300.0}, {"step": "LEVEL", "sim_t": 3, "passes": new.passes, "level_mm": [9.2, 9.7], "planned_mm": [10.3, 10.6]},
          {"step": "WELD", "sim_t": 5, "pass_index": 3, "length_mm": 300.0}]
    assert lines_at(ev, 2.5, -1)["title"] == "높이 다시 재기" and lines_at(ev, 2.5, -1)["detail"].startswith("마지막 층")
    early = [*ev[:3], {**ev[3], "before_pass": job.passes - 2}, *ev[4:]]
    assert lines_at(early, 2.5, -1)["detail"].startswith("다음 층")
    assert lines_at(ev, 3.5, -1)["title"] == "계획 변경" and "9.2~9.7 mm" in lines_at(ev, 3.5, -1)["detail"]
    assert lines_at(ev, 4.0, 3)["detail"].startswith(f"{new.passes}패스 중 4번째")


def test_shallow_groove_needs_plate_on_both_sides():
    """시야 끝에 걸려 한쪽 판이 안 보이는 얕은 홈은 믿지 않는다 (아크 빛 잡음을 31 mm 옆의 홈으로 읽은 적이 있다)."""
    g, y = VGroove(12, 60), np.linspace(-32, 31, 220)
    def look(center):
        d = np.clip((g.width(12) / 2 - np.abs(y - center)) / g._tan, 0, 1.0)
        return find_groove(np.c_[y, 100 + d + np.random.default_rng(0).normal(0, 0.02, len(y))], g, np.random.default_rng(0))
    assert abs(look(0)[0]) < 0.1 and look(24) is None


@pytest.mark.parametrize("step", [1.2, -1.2])
def test_shallow_groove_between_plates_of_different_height(step):
    """두 판 높이가 1.2 mm 다르면 (BAM WID631 의 고저차) 판 윗면 직선이 한쪽 판에만 맞는다 → 반대쪽 판을 따로 찾아 얕은 홈을 그대로 잰다.
    판 위의 5 mm 물체는 판으로 보지 않는다."""
    g, y = VGroove(12, 60), np.linspace(-40, 40, 320)
    d = np.clip((g.width(12) / 2 - np.abs(y)) / g._tan, 0, 1.5)
    z = 100 + d - step * (y > 0) - 5.0 * ((y > -38) & (y < -33)) + np.random.default_rng(0).normal(0, 0.02, len(y))
    r = find_groove(np.c_[y, z], g, np.random.default_rng(0))
    assert r is not None and abs(r[0]) < 0.3 and abs(r[2] - g.gap_mm) < 0.5 and 1.0 < r[3] < 2.0


def _weld(wps, gap_at, seed=1, melt_yield=1.0, sees_bead=True, shrink=0.0, bevel=0.0, **cfg):
    seam = Seam(np.array([[-0.1, 0, 0.4], [0.1, 0, 0.4]]), [0, 0, 1])
    ex = KinematicExecutor(load_chain(), Q_HOME, make_tracker(seam, wps, np.random.default_rng(0), gap_at=gap_at, bevel_err_deg=bevel))
    ex.tracker.world.sees_bead = sees_bead
    wf = WeldWorkflow(wps, seam, FixedBase(floor_z=0.30), ex, WorkflowConfig(dt=0.1, seed=seed, pqr_currents=(0.0,), pqr_speeds=(1.0,), **cfg), gap_at=gap_at,
                      melt_yield=melt_yield, shrink_mm_kj=shrink, bevel_err_deg=bevel)
    return wf, wf.run()


def test_uneven_gap_is_measured_and_filled(wps):
    """틈이 1 → 7 mm 로 벌어지는 이음을 끝까지 채운다. 도면 틈으로 정한 패스로는 덜 찬다."""
    gap_at = lambda s: 1.0 + 30.0 * s                                   # noqa: E731
    wf, (r,) = _weld(wps, gap_at)
    plan = next(e for e in wf.rec.events if e["step"] == "FILL_PLAN")
    assert np.abs(np.array(plan["gap_mm"]) - gap_at(np.array(plan["s_mm"]) / 1000)).max() < 0.35 and plan["measured"]        # 처음 35 mm 는 레이저가 못 봐서 이어 그은 값
    assert wf.state == State.DONE and r.inspection.passed and r.inspection.underfill_mm < 0 and r.inspection.path_rms_mm < 0.3
    assert sum(e["step"] == "WELD" and not e["known"] for e in wf.rec.events) == plan["passes"] > wps.passes
    seg = wf._segments()[0]
    blind = replace(wf._weld(seg, wps), wps=fill.plan(wps, [[0.0, 200.0], [0.0, 0.0]]))        # 틈을 0 으로 믿은 조건
    res = wf._inspect(seg, blind)
    assert not res.passed and any("덜 채움" in x for x in res.reasons)


@pytest.mark.parametrize("melt_yield", [0.75, 0.9, 1.05])
def test_last_layer_makes_up_for_lost_metal(wps, melt_yield):
    """쇳물이 예상보다 적게(또는 많이) 붙어도 마지막 층 앞에서 높이를 다시 재어 같은 높이로 마무리한다."""
    wf, (r,) = _weld(wps, lambda s: 4.0, melt_yield=melt_yield)
    assert r.inspection.passed and -1.0 < r.inspection.underfill_mm < 0.3, r.inspection
    e = next(e for e in wf.rec.events if e["step"] == "LEVEL")
    assert (np.mean(e["level_mm"]) < np.mean(e["planned_mm"])) == (melt_yield < 1)


def test_groove_that_closes_while_welding(wps):
    """층을 쌓을 때마다 틈이 좁아져도 (입열 1 kJ/mm 에 0.5 mm) 홈을 놓치지 않고, 넘치기 전에 높이를 다시 재어 마무리한다."""
    wf, (r,) = _weld(wps, lambda s: 6.0, shrink=0.5)
    e = next(e for e in wf.rec.events if e["step"] == "LEVEL")
    plan = next(e for e in wf.rec.events if e["step"] == "FILL_PLAN")
    assert e["closed_mm"] > 1.0 and e["before_pass"] < plan["passes"] - 1                     # 마지막 층까지 기다리지 않고 앞당겨 쟀다
    tr = wf.exec.tracker                                                                        # 믿어 줄 양에는 한계가 있다
    tr.expect(fill.plan(wps, [[0.0, 200.0], [6.0, 6.0]]))
    tr.gaps = [(0.001 * k, 1.0, np.nan) for k in range(100)]
    assert tr.narrowed() == tr.CLOSES[1]
    assert r.inspection.passed and -1.6 < r.inspection.underfill_mm < 0.0, r.inspection


@pytest.mark.parametrize("bevel, gap", [(-3.3, 3.0), (-3.3, 0.5), (3.0, 3.0), (0.5, 3.0)])
def test_real_bevel_angle_is_measured(wps, bevel, gap):
    """가스 절단한 면은 도면 각과 다르다 (BAM 실물 시편: 50도 도면에 46.7도). 도면 각으로 틈을 세면 12 mm 판에서 3.3도에 0.9 mm 틀리고,
    틈이 좁으면 음수가 되어 용접을 거부한다. 처음 훑을 때 두 벽의 기울기로 각을 재서 틈과 홈을 계산한다. 1도 안의 차이는 도면 각 그대로."""
    wf, (r,) = _weld(wps, lambda s: gap, bevel=bevel)
    plan = next(e for e in wf.rec.events if e["step"] == "FILL_PLAN")
    assert abs(plan["bevel_seen_deg"] - (60.0 + bevel)) < 0.5
    assert plan["bevel_deg"] == (None if abs(bevel) <= 1.0 else plan["bevel_seen_deg"])
    assert abs(np.median(plan["gap_mm"]) - gap) < 0.3, plan["gap_mm"]
    assert wf.state == State.DONE and r.inspection.passed and -1.0 < r.inspection.underfill_mm < 0.3, r.inspection


def test_without_the_second_look_lost_metal_leaves_a_dip(wps):
    _, (r,) = _weld(wps, lambda s: 4.0, melt_yield=0.75, sees_bead=False, max_repairs=0)
    assert not r.inspection.passed and r.inspection.underfill_mm > 1.0


def test_too_wide_gap_is_left_to_a_person(wps):
    wf, (r,) = _weld(wps, lambda s: 9.5)
    assert r.inspection is None and "허용범위" in r.info["cannot_fill"]
    assert not any(e["step"] == "WELD" for e in wf.rec.events) and any(e["step"] == "CANNOT_FILL" for e in wf.rec.events)


def test_column_corner_gap(monkeypatch):
    """모서리를 도는 기둥 이음에서도 틈을 잰다. 처음 자리와 다시 만나는 마지막 구간만 (네 구간이면 10분쯤 걸린다)."""
    whole = WeldWorkflow._segments
    monkeypatch.setattr(WeldWorkflow, "_segments", lambda self: whole(self)[-1:])
    out = run_offline.run("amr", "column", 0, None, gap_mm=(2.0, 5.0))
    assert all(s["pass"] and s["underfill_mm"] < 0 for s in out["segments"]), out


def test_bead_check_follows_the_gap(wps):
    """검사 AI 는 자리마다의 틈으로 쌓은 비드를 정상으로 보고, 그 위의 언더컷은 찾는다."""
    from weldsim.bead import Bead, Defect, build_bead
    from weldsim.bead_check import Bank, scan

    rng, seam = np.random.default_rng(0), Seam(np.array([[0, 0, 0], [0.2, 0, 0.0]]), [0, 0, 1])

    def look(gap, *defects):
        job = fill.plan(wps, [[0.0, 200.0], gap])
        x = np.arange(0, 0.2, 0.0003)
        arc = np.column_stack([x, np.full_like(x, rng.uniform(-3e-4, 3e-4)), np.full_like(x, 0.009)])
        return scan(Bead(build_bead(arc, job, job.passes - 1).segments, list(defects)), seam, job, rng)
    s, z = look([0.0, 8.0])
    proud = (z > 12.05).sum(axis=1)                                                          # 판보다 솟은 칸의 수 = 비드 폭
    assert proud[-20:].mean() - proud[:20].mean() > 8                                         # 8 mm 벌어진 끝에서 그만큼 넓다
    many = lambda n: [look(rng.uniform(0, 8, 2).tolist())[1] for _ in range(n)]              # noqa: E731
    bank = Bank(many(40), many(8))
    assert bank.limit < 0.3 and not any(bank.spots(*look(rng.uniform(0, 8, 2).tolist())) for _ in range(5))
    spots = bank.spots(*look([2.0, 6.0], Defect("undercut", np.array([0.1, 0, 0.009]), 0.5)))
    assert any(a - 3 <= 100 <= b + 3 for a, b, _ in spots), spots


def test_wide_layer_is_marked_outside_prequalified_width():
    """위빙을 넓혀 한 줄로 쌓는 층이 사전 인정 폭(아래보기 16 mm, 수직 25 mm)을 넘으면 기록에 남는다. 로봇의 행동은 그대로."""
    one, up = load_wps(ROOT / "config" / "wps" / "1G.json"), load_wps(ROOT / "config" / "wps" / "3G.json")
    s = lambda w, g: fill.summary(fill.plan(w, [[0.0, 300.0], [g, g]]))     # noqa: E731
    assert s(one, 0.0)["single_layer_prequalified"] and not s(one, 8.0)["single_layer_prequalified"]
    assert s(up, 8.0)["single_layer_prequalified"] and 16.0 < s(one, 8.0)["layer_width_max_mm"] <= 25.0
