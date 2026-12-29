import copy
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from weldsim.agent import (KeywordRetriever, RetrievalPolicy, agentic_search,  # noqa: E402
                           TOOL_SPECS, WeldToolbox)
from weldsim.agent.llm import run_agent  # noqa: E402
from weldsim.bases import FixedBase  # noqa: E402
from weldsim.bead import Defect  # noqa: E402
from weldsim.robot import Q_HOME, load_chain  # noqa: E402
from weldsim.seam import Seam  # noqa: E402
from weldsim.site.targets import SiteTargets  # noqa: E402
from weldsim.executor import KinematicExecutor  # noqa: E402
from weldsim.workflow import WorkflowConfig  # noqa: E402
from weldsim.wps import load_wps, save_wps  # noqa: E402

DOCS = {
    "WPS-SIM-001.md": "WPS-SIM-001\n\n재질 SM490, 자세 1G, 두께 12 mm, GMAW. 예열 20도, 입열량 0.5~1.5 kJ/mm.",
    "WPS-LNG-3G-012.md": "WPS-LNG-3G-012\n\n재질 9%Ni, 자세 3G 수직, SMAW 니켈계 봉. 입열량 상한 2.5 kJ/mm.",
    "규격요약.md": "기공 허용 크기 3 mm 이하. 균열과 융합불량은 허용하지 않는다.",
}


def test_policy_skip_and_retrieve():
    p = RetrievalPolicy()
    assert not p.should_retrieve("다음 진행해")
    assert p.should_retrieve("9%Ni 3G 예열 기준은?")


def test_agentic_search_ok_and_no_evidence():
    r = KeywordRetriever(DOCS)
    ok = agentic_search(r, "9%Ni 수직 이음 WPS", required=["3G"])
    assert ok.status == "ok" and any("LNG" in p.source for p in ok.passages)
    none = agentic_search(r, "알루미늄 6G WPS", required=["A5083"])
    assert none.status == "no_evidence" and len(none.queries) >= 2


def _toolbox(tmp_path, approve=True):
    wps = load_wps(ROOT / "config" / "wps" / "1G.json")
    save_wps(replace(wps, passes=1, pass_range=None, root_gap_mm=None), tmp_path / "WPS-SIM-001.json")
    return WeldToolbox(
        Seam(np.array([[-0.1, 0, 0.4], [0.1, 0, 0.4]]), [0, 0, 1]),
        FixedBase(floor_z=0.30, rng=np.random.default_rng(0)),
        KinematicExecutor(load_chain(), Q_HOME),
        KeywordRetriever(DOCS), tmp_path, approve_fn=lambda m: approve,
        cfg=WorkflowConfig(dt=0.2))


def test_tool_specs_shape():
    names = {t["name"] for t in TOOL_SPECS}
    assert {"search_docs", "select_wps", "weld_segment", "inspect_segment"} <= names
    for t in TOOL_SPECS:
        json.dumps(t)
        assert t["input_schema"]["type"] == "object"


def test_weld_requires_wps_and_approval(tmp_path):
    tb = _toolbox(tmp_path, approve=False)
    assert "error" in tb.call("plan_segments")                  # WPS 없이 거부
    sel = tb.call("select_wps", {"base_metal": "SM490", "position": "1G", "thickness_mm": 12})
    assert sel["status"] == "selected" and sel["evidence"]
    assert "error" in tb.call("weld_segment", {"segment": 0})    # 자격 시험 전
    tb.call("plan_segments")
    assert "error" in tb.call("weld_segment", {"segment": 0})    # 베이스를 옮기기 전
    tb.call("move_base", {"segment": 0})
    out = tb.call("weld_segment", {"segment": 0})
    assert out["status"] == "not_approved"                      # 승인 없으면 아크 안 켬
    assert "WELD" not in tb.rec.summary()


def test_full_tool_sequence(tmp_path):
    tb = _toolbox(tmp_path, approve=True)
    assert tb.call("select_wps", {"base_metal": "SM490", "position": "1G", "thickness_mm": 12})["status"] == "selected"
    plan = tb.call("plan_segments")
    assert plan["count"] == 1
    assert tb.call("move_base", {"segment": 0})["ok"]
    assert tb.call("weld_segment", {"segment": 0})["status"] == "welded"
    insp = tb.call("inspect_segment", {"segment": 0})
    assert "passed" in insp
    rep = tb.call("report")
    assert rep["wps"] == "WPS-SIM-001" and 0 in rep["segments"]
    assert "error" in tb.call("weld_segment", {"segment": 0})    # 두 번 용접하지 않는다
    assert "error" in tb.call("select_wps", {"base_metal": "SM490", "position": "1G", "thickness_mm": 12})      # 용접한 뒤 WPS 를 바꾸지 않는다
    assert _toolbox(tmp_path).call("select_wps", {"base_metal": "9%Ni", "position": "4G", "thickness_mm": 20})["status"] == "no_match"


def test_failures_cannot_be_undone_by_retrying(tmp_path):
    """자격 시험 불합격과 용접 중단은 같은 도구를 다시 불러도 풀리지 않는다."""
    from weldsim.sensor import SeamNotFound
    pick = {"base_metal": "SM490", "position": "1G", "thickness_mm": 12}
    tb = _toolbox(tmp_path)
    tb.cfg = replace(tb.cfg, qualify_rms_mm=1e-9)               # 절대 통과할 수 없는 기준
    tb.call("select_wps", pick)
    assert tb.call("plan_segments")["status"] == "not_qualified"
    tb.cfg = replace(tb.cfg, qualify_rms_mm=None)
    assert "error" in tb.call("plan_segments") and "error" in tb.call("select_wps", pick)

    tb = _toolbox(tmp_path)
    tb.call("select_wps", pick); tb.call("plan_segments"); tb.call("move_base", {"segment": 0})

    def lost(*a, **k):
        raise SeamNotFound("홈을 놓침")
    weld, tb._wf._weld = tb._wf._weld, lost
    assert tb.call("weld_segment", {"segment": 0})["status"] == "seam_not_found"
    tb._wf._weld = weld
    for tool in ("weld_segment", "inspect_segment", "repair_segment"):
        assert "error" in tb.call(tool, {"segment": 0}), tool
    assert "error" in tb.call("select_wps", pick)
    assert tb.call("report")["segments"][0]["interrupted"]


def test_welded_target_cannot_be_reopened(targets, tmp_path):
    """다른 이음에 갔다 와도 보수 횟수·용접 상태가 초기화되지 않는다."""
    tb = _toolbox(tmp_path)
    a, b = [s["seam_id"] for s in targets.list("고로 2구역")[:2]]
    tb.targets = targets
    assert tb.call("open_target", {"seam_id": a})["status"] == "opened"
    assert tb.call("open_target", {"seam_id": a})["status"] == "opened"       # 시작 전에는 다시 열어도 된다
    tb._last[0] = {"weld": None}
    assert "error" in tb.call("open_target", {"seam_id": a})
    assert tb.call("open_target", {"seam_id": b})["status"] == "opened"
    assert "error" in tb.call("open_target", {"seam_id": a})


def test_wps_without_evidence_is_rejected(tmp_path):
    tb = _toolbox(tmp_path)
    tb.retriever = KeywordRetriever({"규격요약.md": DOCS["규격요약.md"]})
    assert tb.call("select_wps", {"base_metal": "SM490", "position": "1G", "thickness_mm": 12})["status"] == "all_rejected"
    assert tb.wps is None


def test_repair_needs_approval_and_has_a_limit(tmp_path):
    ok = [True]
    tb = _toolbox(tmp_path)
    tb.approve_fn = lambda m: ok[0]
    tb.call("select_wps", {"base_metal": "SM490", "position": "1G", "thickness_mm": 12})
    tb.call("plan_segments"); tb.call("move_base", {"segment": 0}); tb.call("weld_segment", {"segment": 0})
    assert "error" in tb.call("repair_segment", {"segment": 0})                 # 검사 전에는 보수할 수 없다
    bead = tb._last[0]["weld"].bead

    def break_it():
        b = tb._last[0]["weld"].bead
        b.defects = [Defect("crack", b.segments[len(b.segments) // 2].center, 2.0)]
        assert not tb.call("inspect_segment", {"segment": 0})["passed"]
    break_it()
    ok[0] = False
    assert tb.call("repair_segment", {"segment": 0})["status"] == "not_approved"
    assert tb._last[0]["weld"].bead is bead and "GRIND" not in tb.rec.summary()  # 갈지도 않았다
    ok[0] = True
    for n in (1, 2):
        assert tb.call("repair_segment", {"segment": 0})["attempt"] == n
        break_it()
    assert tb.call("repair_segment", {"segment": 0})["status"] == "limit"


# --------------------------------------------------------------------------- 대상 목록 + LLM 루프
class FakeClaude:
    """정해진 순서로 도구를 부르는 가짜 응답. 루프가 API 에 무엇을 보내는지 확인한다."""

    def __init__(self, turns):
        self.turns, self.sent = list(turns), []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.sent.append(copy.deepcopy(kw))
        t = self.turns.pop(0)
        calls = t(kw["messages"]) if callable(t) else t
        if isinstance(calls, str):
            content, stop = [SimpleNamespace(type="text", text=calls)], "end_turn"
        else:
            content = [SimpleNamespace(type="tool_use", id=f"t{len(self.sent)}_{i}", name=n, input=a) for i, (n, a) in enumerate(calls)]
            stop = "tool_use"
        return SimpleNamespace(content=content, stop_reason=stop, model="fake", usage=SimpleNamespace(input_tokens=1, output_tokens=1))


@pytest.fixture(scope="module")
def targets():
    return SiteTargets(0.25)


def _site_box(targets, approve=True):
    return WeldToolbox(None, None, None, KeywordRetriever.from_dir(ROOT / "docs" / "corpus", ("*.md",)), ROOT / "config" / "wps",
                       approve_fn=lambda m: approve, targets=targets)


def _last_result(messages):
    return json.loads(messages[-1]["content"][0]["content"])


def test_one_sentence_runs_the_whole_job(targets):
    """'고로 2구역 수직 이음 진행해' 한 문장 → 검색, 대상, WPS, 계획, 이동, 승인, 용접, 검사가 이어지고 근거가 기록된다."""
    box = _site_box(targets)
    wps = {"base_metal": "SM490", "position": "3G", "thickness_mm": 12}
    client = FakeClaude([
        [("search_docs", {"query": "고로 2구역 수직 이음", "required": ["고로 2구역", "3G"]})],
        [("list_targets", {"area": "고로 2구역", "position": "3G"})],
        lambda m: [("open_target", {"seam_id": _last_result(m)["targets"][0]["seam_id"]})],
        [("select_wps", {**wps, "position": "1G"})],                                   # 잘못 고르면 막힌다
        [("select_wps", wps)],
        [("plan_segments", {})],
        [("move_base", {"segment": 0}), ("weld_segment", {"segment": 0})],
        [("inspect_segment", {"segment": 0})],
        [("report", {})],
        "끝"])
    assert run_agent(client, box, "고로 2구역 수직 이음 진행해", say=lambda s: None) == "끝"
    ev = box.rec.events
    tools = [(e["tool"], e["result"]) for e in ev if e["step"] == "TOOL"]
    assert all("error" not in out for name, out in tools if name != "select_wps")
    picks = [out for name, out in tools if name == "select_wps"]
    assert "error" in picks[0] and picks[1]["wps_id"] == "WPS-SIM-003" and picks[1]["evidence"]
    steps = [e["step"] for e in ev if e["step"] not in ("TOOL", "AGENT")]
    order = ["REQUEST", "TARGET", "WPS_CHECK", "PQR", "QUALIFY", "SETTLE", "APPROVAL", "WELD", "INSPECT"]
    assert [steps.index(s) for s in order] == sorted(steps.index(s) for s in order)
    first = client.sent[0]
    assert all(t["strict"] and t["input_schema"]["additionalProperties"] is False for t in first["tools"])
    for m in client.sent[-1]["messages"][1::2]:                                         # 도구 호출마다 결과가 같은 번호로 돌아간다
        reply = client.sent[-1]["messages"][client.sent[-1]["messages"].index(m) + 1]["content"]
        assert [b.id for b in m["content"]] == [x["tool_use_id"] for x in reply]


def test_target_the_robot_cannot_stand_on(targets):
    """자석이 모자라는 면이면 시험 동작도 하지 않고 멈추며, 다시 열어 우회할 수 없다."""
    box = _site_box(targets)
    box.call("open_target", {"seam_id": "BF_H2_0"})
    assert box.call("select_wps", {"base_metal": "SM490", "position": "2G", "thickness_mm": 12})["status"] == "selected"
    out = box.call("plan_segments")
    assert out["status"] == "cannot_stand" and "흡착 부족" in out["message"]
    assert "QUALIFY" not in [e["step"] for e in box.rec.events]
    assert "흡착 부족" in box.call("plan_segments")["error"] and "흡착 부족" in box.call("open_target", {"seam_id": "BF_H2_0"})["error"]


def test_tank_without_wps_stops(targets, tmp_path):
    """9%Ni 절차서가 없는 현장이면 탱크는 열 수 있어도 용접 조건을 고를 수 없다."""
    box = _site_box(targets)
    for p in (ROOT / "config" / "wps").glob("?G.json"):                                                        # SM490 절차서만
        (tmp_path / p.name).write_text(p.read_text(encoding="utf-8"), encoding="utf-8")
    box.wps_dir = tmp_path
    assert box.call("search_docs", {"query": "9%Ni 4G 예열 온도", "required": ["9%Ni", "4G", "예열"]})["status"] == "no_evidence"
    seam = box.call("list_targets", {"area": "연료탱크 1호기", "position": "3G"})["targets"][0]
    box.call("open_target", {"seam_id": seam["seam_id"]})
    assert box.call("select_wps", {"base_metal": "9%Ni", "position": "3G", "thickness_mm": 12})["status"] == "no_match"
    assert "error" in box.call("select_wps", {"base_metal": "SM490", "position": "3G", "thickness_mm": 12})     # 다른 재질로 돌려 막지 못한다
    assert "error" in box.call("plan_segments")
    assert "error" in box.call("open_target", {"seam_id": "BF_V99_0_0"})


def test_tank_is_welded_by_the_vacuum_walker_without_magnets(targets):
    """9%Ni 탱크: 전용 절차서를 근거와 함께 고르고, 자석발이 아니라 진공발이 맡아 합격한다."""
    box = _site_box(targets)
    box.approve_fn = lambda msg: True
    seam = box.call("list_targets", {"area": "연료탱크 1호기", "position": "3G"})["targets"][0]
    assert box.call("open_target", {"seam_id": seam["seam_id"]})["robot"] == "vacuum"
    wps = box.call("select_wps", {"base_metal": "9%Ni", "position": "3G", "thickness_mm": 12})
    assert wps["wps_id"] == "WPS-SIM-007" and any("WPS-SIM-007.md" in e["source"] for e in wps["evidence"])
    assert box.wps.interpass_max_c == 150 and box.call("plan_segments")["status"] == "planned"
    assert box.call("move_base", {"segment": 0})["ok"] and box.call("weld_segment", {"segment": 0})["status"] == "welded"
    assert box.call("inspect_segment", {"segment": 0})["path_rms_mm"] < 0.3


def test_corpus_matches_code_and_search_quality():
    """코퍼스의 정답 조각이 실제로 있고, 검색이 정한 수준을 지킨다 (답이 없는 질문은 모두 멈춘다)."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import eval_rag
    r = eval_rag.score(*eval_rag.load())
    assert r["recall@5"] >= 0.9 and r["stopped"] == 1.0, r["wrong"]
