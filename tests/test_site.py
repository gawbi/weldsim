import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from weldsim.site import build_site, random_cell  # noqa: E402
from weldsim.site.targets import SiteTargets  # noqa: E402
from weldsim.workflow import WeldWorkflow, WorkflowConfig  # noqa: E402
from weldsim.wps import load_wps  # noqa: E402


def _same(a, b):
    return (np.array_equal(a.box_T, b.box_T) and np.array_equal(a.box_size, b.box_size)
            and np.array_equal(a.rod_T, b.rod_T) and list(a.rod_mat) == list(b.rod_mat)
            and [p["name"] for p in a.panels] == [p["name"] for p in b.panels]
            and [(s.name, s.as_built.tolist()) for s in a.seams] == [(s.name, s.as_built.tolist()) for s in b.seams])


def test_same_seed_same_site():
    assert _same(build_site(3).at(0.5), build_site(3).at(0.5))
    assert not _same(build_site(3).at(0.5), build_site(4).at(0.5))


def test_progress_only_adds():
    s = build_site(0)
    n = [(len(a.box_T), len(a.rod_T), len(a.panels), len(a.done)) for a in (s.at(p / 10) for p in range(11))]
    assert all(np.all(np.array(b) >= np.array(a)) for a, b in zip(n, n[1:]))
    assert s.at(0.0).panels == [] and s.at(0.0).seams == []              # 빈 부지
    full = s.at(1.0)
    assert len(full.box_T) == len(s._box) and full.seams == [] and len(full.done) == len(s.seams)     # 완공
    assert len(s.at(0.4).seams) > 50                                     # 한창일 때는 동시에 할 일이 많다


def test_seams_are_weldable():
    s = build_site(0)
    for q in s.seams:
        assert 0.3 < q.seam.length < 0.7 and q.ready < q.done <= 1.0
        n, t = q.seam.surface_normal, np.diff(q.seam.points, axis=0)
        assert abs(np.linalg.norm(n) - 1) < 1e-9 and np.abs(t @ n).max() < 0.05 * np.linalg.norm(t, axis=1).max() + 1e-9
        shift = q.real.points[0] - q.seam.points[0]
        assert np.linalg.norm(shift) <= 0.05 * np.sqrt(2) + 1e-9
    assert {q.position for q in s.seams} == {"1G", "2G", "3G"}


def test_spider_is_judged_on_the_course_it_stands_on():
    """원주 이음은 위쪽 단에 서서 용접한다. 경사가 바뀌는 경계에서 아래쪽 단으로 판정하면 안 된다."""
    t = SiteTargets()
    sm = {s.name: s for s in t.site.seams}
    wps = load_wps(ROOT / "config" / "wps" / "2G.json")

    def steps(name):
        j = t.job(sm[name])
        wf = WeldWorkflow(wps, j.seam, j.base, j.make_executor(wps), WorkflowConfig(max_segment_m=0.55), site_error=j.site_error)
        wf.run()
        assert j.base.pose[2, 3] > j.seam.points[0, 2] + 0.3
        return wf.rec.events

    ev = steps("BF_H2_0")                                                # 수직 노상 → 벌어지는 보쉬
    assert "흡착 부족" in ev[-1]["reason"] and "QUALIFY" not in [e["step"] for e in ev]      # 설 수 없으면 팔을 움직이기 전에 멈춘다
    assert steps("BF_H4_0")[-1]["final_pass"]                            # 보쉬 → 수직 노복


@pytest.mark.parametrize("kind", ["blast_furnace", "tank", "deck", "rack"])
def test_random_cell(kind):
    s, p, pick, base = random_cell(7, kind)
    assert pick.name in {q.name for q in s.at(p).seams}                  # 고른 이음은 그 시점에 할 수 있는 일
    again = random_cell(7, kind)
    assert again[1] == p and again[2].name == pick.name and np.array_equal(again[2].as_built, pick.as_built)


def test_crew_gives_every_seam_one_robot():
    """로봇 편성: 이음마다 한 대, 한 로봇은 한 번에 한 곳, 용접 중에는 그 이음 앞에 서 있다."""
    from weldsim.site.crew import crew, weldable
    from weldsim.site.plant import build_site
    site = build_site(0)
    robots = crew(site)
    jobs = [s.name for r in robots for s in r.jobs]
    assert sorted(jobs) == sorted(s.name for s in site.seams if weldable(s))
    for r in robots:
        assert all(a.done <= b.ready for a, b in zip(r.jobs, r.jobs[1:]))
    for p in (0.3, 0.5):
        welding = [(T, s) for T, s in (r.at(p) for r in robots) if s is not None]
        assert len(welding) > 50
        for T, s in welding:
            assert np.linalg.norm(T[:3, 3] - s.seam.points.mean(axis=0)) < 1.2 and s.ready <= p < s.done


def test_plant_totals_add_up(tmp_path):
    """누적 수치는 기록 파일의 합이고, 아직 끝나지 않은 이음은 세지 않는다."""
    from weldsim.records import WeldRecord
    from weldsim.stats import plant_totals
    for k, (done, ok) in enumerate(((0.2, True), (0.4, True), (0.4, False))):
        rec = WeldRecord(tmp_path / f"s{k}.jsonl")
        rec.log("JOB", seam_id=f"s{k}", area="시험", position="1G", robot="amr", ready=done - 0.1, done=done)
        rec.log("WELD", length_mm=500.0)
        rec.log("INSPECT", segment=0, passed=ok, rms_mm=0.1)
        rec.log("RECORD", segment=0, final_pass=ok, repairs=k, length_mm=500.0)
    rec = WeldRecord(tmp_path / "s9.jsonl")
    rec.log("JOB", seam_id="s9", area="시험", position="2G", robot="spider", ready=0.1, done=0.2)
    rec.log("ABORT", reason="WPS 없음")
    rec = WeldRecord(tmp_path / "s10.jsonl")              # 첫 층 뒤에 홈을 놓쳐 멈춘 이음도 사유가 남아야 한다
    rec.log("JOB", seam_id="s10", area="시험", position="1G", robot="amr", ready=0.1, done=0.2)
    rec.log("WELD", length_mm=500.0)
    rec.log("SEAM_NOT_FOUND", segment=0, reason="홈을 놓침")
    early, late = plant_totals(tmp_path, 0.35), plant_totals(tmp_path, 1.0)
    assert (early["segments_done"], early["robots_active"], early["weld_km"]) == (1, 2, 0.0005)
    assert (late["segments_done"], late["segments_failed"], late["repairs"], late["weld_km"]) == (2, 1, 3, 0.001)
    assert late["not_welded"] == {"WPS 없음": 1, "홈을 놓침": 1} and late["seams_for_robots"] == 3


def test_sky_mix_keeps_brightness(tmp_path, monkeypatch):
    """돔 조명 하나로 섞은 하늘: 색은 단계로 끊겨도 전체 밝기는 세기의 합과 같아야 한다."""
    from weldsim.site import sky
    monkeypatch.setattr(sky, "_sky", lambda n: {"day": (np.full((4, 8, 3), 0.5), 0.5), "night": (np.full((4, 8, 3), 0.01), 0.01)}[n])
    monkeypatch.setattr(sky, "files", lambda f: {"day": "day.hdr", "night": "night.hdr"})
    shown = {}
    monkeypatch.setattr(sky, "write_hdr", lambda p, img: shown.__setitem__(str(p), img.mean()))
    path, k = sky.mix(tmp_path, {"day": 300.0, "night": 9000.0})
    assert k * shown[path] == pytest.approx(300 * 0.5 + 9000 * 0.01)
    assert sky.mix(tmp_path, {"day": 700.0, "night": 0.0}) == ("day.hdr", pytest.approx(700.0))
    assert sky.mix(tmp_path, {"day": 0.0})[1] == 0.0


def test_person_pose_turns_children_with_parent():
    """위팔을 내리면 손도 따라 내려오고, 움직이지 않은 관절은 제자리에 있다."""
    from weldsim.isaac.people import pose_joints
    names = ["Hip", "Hip/Arm", "Hip/Arm/Hand", "Hip/Leg"]
    rest = np.tile(np.eye(4), (4, 1, 1))
    rest[:, :3, 3] = [[0, 0, 1], [0.2, 0, 1.4], [0.7, 0, 1.4], [0.1, 0, 0.5]]
    L = pose_joints(names, rest, [("Arm", "y", 90)])
    W = {0: L[0]}; W[1] = W[0] @ L[1]; W[2] = W[1] @ L[2]; W[3] = W[0] @ L[3]
    assert np.allclose(W[2][:3, 3], [0.2, 0, 0.9]) and np.allclose(W[1][:3, 3], rest[1, :3, 3]) and np.allclose(W[3], rest[3])
