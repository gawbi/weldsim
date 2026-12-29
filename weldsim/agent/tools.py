"""에이전트용 도구: 스키마 + 실행기.

TOOL_SPECS 는 공급자 중립 JSON 스키마(name / description / input_schema)다.
Claude·OpenAI·로컬 LLM 어느 쪽이든 이 목록을 그대로 도구 정의로 넘기면 된다.

안전장치는 모두 코드에 있다 (LLM 이 틀려도 여기서 막힌다).
  - select_wps : validate() 통과, 작업 대상과 같은 재질·자세, 근거 문서가 있는 WPS 만 선택됨
  - plan_segments : PQR 조건 탐색과 로봇 자격 시험을 통과해야 구간이 나온다
  - weld_segment : 자격·베이스 이동을 마친 구간만, 한 번만, 아크 시작 전 approve_fn 승인 뒤에
  - repair_segment : 검사 불합격 구간만, 승인 뒤에, 횟수 제한
  - 자격 시험 불합격, 용접 중단, 이미 용접한 이음은 도구로 되돌릴 수 없다 (다시 열거나 다시 시험할 수 없고 사람이 새로 시작해야 한다)
  - 모든 도구 결과와 근거 문서 출처는 WeldRecord 에 남는다
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable


from ..bases.base import MobileBase
from ..fill import CannotFill, summary
from ..records import WeldRecord
from ..seam import Seam
from ..sensor import SeamNotFound
from ..site.targets import Job, SiteTargets
from ..workflow import CannotStand, WeldWorkflow, WorkflowConfig, blocking
from ..wps import WPS, load_wps
from .retrieval import Retriever, agentic_search

TOOL_SPECS = [
    {"name": "search_docs",
     "description": "용접 근거 문서(WPS·PQR·규격·검사기록·BIM 부재정보)를 검색한다. "
                    "용접 조건·판정·규격 질문에는 반드시 먼저 호출한다. status 가 no_evidence 면 추측하지 말고 사람에게 묻는다.",
     "input_schema": {"type": "object", "properties": {
         "query": {"type": "string"},
         "required": {"type": "array", "items": {"type": "string"},
                      "description": "결과에 반드시 있어야 할 조건어 (예: 9%Ni, 3G)"}},
         "required": ["query"]}},
    {"name": "list_targets",
     "description": "지금 용접할 수 있는 이음을 구역별로 보여 준다. 구역 이름과 구역이 가리키는 범위는 search_docs 로 '용접 대상 목록'에서 확인한다. "
                    "area 를 비우면 구역별 개수만 돌려준다.",
     "input_schema": {"type": "object", "properties": {
         "area": {"type": "string", "description": "예: 고로 2구역"},
         "position": {"type": "string", "enum": ["1G", "2G", "3G", "4G"], "description": "1G 바닥, 2G 수평, 3G 수직, 4G 위보기"}}}},
    {"name": "open_target",
     "description": "이음 하나를 작업 대상으로 연다. 재질·자세·두께와 맡을 로봇을 돌려준다. 이전 대상에서 하던 일은 여기서 끝난다.",
     "input_schema": {"type": "object", "properties": {"seam_id": {"type": "string"}}, "required": ["seam_id"]}},
    {"name": "select_wps",
     "description": "재질·자세·두께에 맞는 WPS 를 고른다. 검증(입열량 등)을 통과하고 근거 문서가 있는 것만 선택된다.",
     "input_schema": {"type": "object", "properties": {
         "base_metal": {"type": "string"}, "position": {"type": "string"},
         "thickness_mm": {"type": "number"}},
         "required": ["base_metal", "position", "thickness_mm"]}},
    {"name": "plan_segments",
     "description": "WPS 범위 안에서 용접 조건을 정하고(PQR), 아크 없이 로봇 경로 자격 시험을 한 뒤, 용접선을 팔 도달범위에 맞는 구간들로 나눈다.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "move_base",
     "description": "베이스를 구간 접근 위치로 옮기고 가반하중·흡착 등 판정 결과를 돌려준다.",
     "input_schema": {"type": "object", "properties": {"segment": {"type": "integer"}},
                      "required": ["segment"]}},
    {"name": "weld_segment",
     "description": "선택된 WPS 로 구간을 용접한다. 아크 시작 전 사람 승인이 필요하다.",
     "input_schema": {"type": "object", "properties": {"segment": {"type": "integer"}},
                      "required": ["segment"]}},
    {"name": "inspect_segment",
     "description": "마지막 용접 결과를 검사해 합격 여부와 사유를 돌려준다.",
     "input_schema": {"type": "object", "properties": {"segment": {"type": "integer"}},
                      "required": ["segment"]}},
    {"name": "repair_segment",
     "description": "불합격 구간에서 결함 자리만 갈아내고 다시 용접한 뒤 검사한다. 사람 승인이 필요하고 구간당 횟수 제한이 있다.",
     "input_schema": {"type": "object", "properties": {"segment": {"type": "integer"}},
                      "required": ["segment"]}},
    {"name": "report",
     "description": "지금까지의 작업 기록 요약(구간별 합격, 보수 횟수, 근거 문서)을 돌려준다.",
     "input_schema": {"type": "object", "properties": {}}},
]


class ToolError(Exception):
    pass


class WeldToolbox:
    def __init__(self, seam: Seam | None, base: MobileBase | None, executor, retriever: Retriever,
                 wps_dir: str | Path, approve_fn: Callable[[str], bool] | None = None,
                 cfg: WorkflowConfig | None = None, record: WeldRecord | None = None, targets: SiteTargets | None = None):
        """작업 하나만 할 때는 seam·base·executor 를 바로 준다. targets 를 주면 LLM 이 open_target 으로 고른다."""
        self.job = None if seam is None else Job(seam, base, lambda wps: executor)
        self.targets = targets
        self.retriever = retriever
        self.wps_dir = Path(wps_dir)
        self.approve_fn = approve_fn or (lambda msg: False)     # 기본: 승인 안 함 (안전 쪽)
        self.cfg = cfg or WorkflowConfig()
        self.rec = record or WeldRecord()
        self.history: list[dict] = []                           # 끝난 대상들의 요약 (report 용)
        self._stopped: dict[str | None, str] = {}               # 이음 → 더 진행할 수 없는 이유. _reset 이 지우지 않는다
        self._reset()

    def _reset(self):
        self.wps: WPS | None = None
        self.wps_evidence: list[dict] = []
        self._wf: WeldWorkflow | None = None
        self._segments: list[Seam] = []
        self._at: int | None = None                             # 베이스가 서 있는 구간
        self._last: dict[int, dict] = {}
        self._repairs: dict[int, int] = {}

    # ------------------------------------------------------------------ 공통
    def specs(self) -> list[dict]:
        return [t for t in TOOL_SPECS if self.targets or t["name"] not in ("list_targets", "open_target")]

    def call(self, name: str, args: dict | None = None) -> dict:
        """LLM 의 도구 호출 하나를 실행. 예외는 {'error': ...} 로 돌려 LLM 이 읽게 한다."""
        args = args or {}
        fn = getattr(self, f"_t_{name}", None)
        if fn is None:
            out = {"error": f"알 수 없는 도구: {name}"}
        else:
            try:
                out = fn(**args)
            except ToolError as e:
                out = {"error": str(e)}
            except TypeError as e:
                out = {"error": f"인자 오류: {e}"}
        self.rec.log("TOOL", tool=name, args=args, result=_brief(out))
        return out

    def _seg(self, i: int) -> Seam:
        if not self._segments:
            raise ToolError("구간이 없음 — plan_segments 먼저")
        if not 0 <= i < len(self._segments):
            raise ToolError(f"구간 번호 범위 밖: 0~{len(self._segments) - 1}")
        return self._segments[i]

    def _ready_seg(self, i: int) -> Seam:
        seg = self._seg(i)
        if self._at != i:
            raise ToolError(f"베이스가 구간 {i} 앞에 없음 — move_base 먼저")
        return seg

    @property
    def _seam_id(self) -> str | None:
        return None if self.job is None else self.job.info.get("seam_id")

    def _check_stopped(self, seam_id: str | None):
        if seam_id in self._stopped:
            raise ToolError(f"멈춘 작업 대상: {self._stopped[seam_id]} — 사람 확인 필요")

    # ------------------------------------------------------------------ 도구들
    def _t_search_docs(self, query: str, required: list[str] | None = None) -> dict:
        r = agentic_search(self.retriever, query, required, force=True)
        return r.to_dict()

    def _t_list_targets(self, area: str | None = None, position: str | None = None) -> dict:
        if self.targets is None:
            raise ToolError("대상 목록이 연결되지 않음")
        if not area:
            return {"areas": {a: len(v) for a in self.targets.areas() if (v := self.targets.list(a, position))}}
        if area not in self.targets.areas():
            raise ToolError(f"없는 구역: {area}. 구역: {', '.join(self.targets.areas())}")
        return {"targets": self.targets.list(area, position)}

    def _t_open_target(self, seam_id: str) -> dict:
        if self.targets is None:
            raise ToolError("대상 목록이 연결되지 않음")
        self._check_stopped(seam_id)
        if self._last and seam_id == self._seam_id:
            raise ToolError("이미 용접을 시작한 작업 대상 — 이어서 진행")
        try:
            job = self.targets.open(seam_id)
        except KeyError:
            raise ToolError(f"지금 용접할 수 있는 이음이 아님: {seam_id}") from None
        if self._last:
            self.history.append(self._summary())
            self._stopped[self._seam_id] = "이미 용접을 시작했다가 떠난 이음"
        self.job = job
        self._reset()
        self.rec.log("TARGET", **job.info)
        return {"status": "opened", **job.info}

    def _t_select_wps(self, base_metal: str, position: str, thickness_mm: float) -> dict:
        if self._last:
            raise ToolError("이 대상은 이미 용접을 시작함 — WPS 를 바꿀 수 없음")
        self._check_stopped(self._seam_id)
        want = {} if self.job is None else self.job.info
        for key, got in (("base_metal", base_metal), ("position", position)):
            if key in want and want[key].lower() != got.lower():
                raise ToolError(f"작업 대상과 다름: {key} 는 {want[key]}")
        if "thickness_mm" in want and abs(want["thickness_mm"] - thickness_mm) > 0.01:
            raise ToolError(f"작업 대상과 다름: 두께는 {want['thickness_mm']} mm")
        cands, rejected = [], []
        for p in sorted(self.wps_dir.glob("*.json")):
            try:
                w = load_wps(p)
            except (ValueError, TypeError, KeyError) as e:
                rejected.append({"file": p.name, "errors": [f"읽을 수 없음: {e}"]})
                continue
            if w.base_metal.lower() != base_metal.lower() or w.position.upper() != position.upper():
                continue
            cands.append((abs(w.thickness_mm - thickness_mm), p.name, w))
        if not cands:
            return {"status": "no_match", "message": f"{base_metal}/{position} WPS 없음 — 사람 확인 필요", "rejected": rejected}
        cands.sort(key=lambda c: c[0])
        for gap, fname, w in cands:
            errs = w.validate()
            if gap > 0.25 * thickness_mm:
                errs.append(f"두께 차이 {gap:.1f} mm 가 큼")
            ev = agentic_search(self.retriever, f"{w.wps_id} {base_metal} {position} 두께 {thickness_mm:g}",
                                required=[w.wps_id], force=True)
            if ev.status != "ok":
                errs.append(f"근거 문서에서 {w.wps_id} 를 찾지 못함")
            if errs:
                rejected.append({"file": fname, "errors": errs})
                continue
            self._reset()
            self.wps = w
            self.wps_evidence = [{"source": p.source, "score": round(p.score, 3)} for p in ev.passages if w.wps_id in p.text]
            return {"status": "selected", "wps_id": w.wps_id, "file": fname,
                    "heat_input_kj_mm": round(w.heat_input(), 3), "evidence": self.wps_evidence, "rejected": rejected}
        return {"status": "all_rejected", "message": "쓸 수 있는 WPS 없음 — 사람 확인 필요", "rejected": rejected}

    def _t_plan_segments(self) -> dict:
        if self.wps is None or self.job is None:
            raise ToolError("WPS 가 선택되지 않음 — select_wps 먼저")
        if not self._segments:
            self._check_stopped(self._seam_id)
            job = self.job
            wf = WeldWorkflow(self.wps, job.seam, job.base, job.make_executor(self.wps), self.cfg, self.rec, site_error=job.site_error)
            wf.check_wps()
            chosen = wf.run_pqr()
            if chosen is None:
                return {"status": "no_condition", "message": "PQR 합격 조건 없음 — 사람 확인 필요"}
            wf.wps = chosen
            self._stopped[self._seam_id] = "로봇 경로 자격 시험을 통과하지 못함"      # 통과해야만 지운다
            try:
                ok = wf.qualify()
            except SeamNotFound as e:
                return {"status": "seam_not_found", "message": str(e)}
            except CannotStand as e:
                self._stopped[self._seam_id] = str(e)
                return {"status": "cannot_stand", "message": f"{e} — 로봇이 설 수 없음, 사람 확인 필요"}
            if not ok:
                return {"status": "not_qualified", "message": "로봇 경로 자격 시험 불합격 — 용접할 수 없음"}
            del self._stopped[self._seam_id]
            self._wf, self.wps, self._segments = wf, chosen, wf._segments()
        q = next(e for e in reversed(self.rec.events) if e["step"] == "QUALIFY")
        return {"status": "planned", "count": len(self._segments), "lengths_m": [round(s.length, 3) for s in self._segments],
                "current_a": self.wps.current_a, "travel_speed_mm_s": self.wps.travel_speed_mm_s, "passes": self.wps.passes,
                "qualify_rms_mm": round(q["rms_mm"], 3)}

    def _t_move_base(self, segment: int) -> dict:
        seg, self._at = self._seg(segment), None
        issues = self._wf._move_base(seg)
        hard = blocking(issues)
        self.rec.log("SETTLE", segment=segment, ok=not hard, issues=hard)
        if not hard:
            self._at = segment
        return {"ok": not hard, "issues": issues, "base": self.job.base.name}

    def _t_weld_segment(self, segment: int) -> dict:
        seg = self._ready_seg(segment)
        if segment in self._last:
            raise ToolError("이미 용접한 구간 — inspect_segment, 불합격이면 repair_segment")
        try:
            job = self._wf.plan_fill(segment, seg)                # 아크를 끈 채 틈부터 잰다
        except CannotFill as e:
            return {"status": "cannot_fill", "message": str(e)}
        except SeamNotFound as e:
            self.rec.log("SEAM_NOT_FOUND", segment=segment, reason=str(e))
            return {"status": "seam_not_found", "message": f"{e} — 사람 확인 필요"}
        how = f"v={job.travel_speed_mm_s:g}mm/s"
        if job.gap_mm is not None:
            f = summary(job)
            how = (f"틈 {f['gap_min_mm']:.1f}~{f['gap_max_mm']:.1f} mm, {f['passes']}패스(마지막 층 앞, 틈이 좁아지면 그 전에 높이를 다시 재어 속도와 패스 수를 고침. 늘어도 한 패스), "
                   f"v={min(v[0] for v in f['speed_mm_s']):g}~{max(v[1] for v in f['speed_mm_s']):g}mm/s")
        msg = (f"구간 {segment} 용접 시작 승인? {self.job.info.get('area', '')} {self.job.info.get('seam_id', '')} WPS={self.wps.wps_id}, "
               f"I={job.current_a:g}A, {how}, 길이 {seg.length:.2f} m")
        if not self._approved(msg):
            return {"status": "not_approved", "message": "사람 승인 없음 — 아크 시작 안 함"}
        self._last[segment] = {"weld": None}                    # 끝까지 용접해야 채운다. 중간에 멈추면 사람에게 넘긴다
        try:
            w = self._wf._weld(seg, job)
        except CannotFill as e:
            return {"status": "cannot_fill", "message": str(e)}
        except SeamNotFound as e:
            self.rec.log("SEAM_NOT_FOUND", segment=segment, reason=str(e))
            return {"status": "seam_not_found", "message": f"{e} — 사람 확인 필요"}
        self._last[segment]["weld"] = w
        return {"status": "welded", "passes": (w.wps or job).passes, "path_rms_mm": round(w.rms_mm, 3),
                **({} if job.gap_mm is None else {"gap_mm": [min(job.gap_mm[1]), max(job.gap_mm[1])]})}

    def _t_inspect_segment(self, segment: int) -> dict:
        if segment not in self._last:
            raise ToolError("이 구간의 용접 결과가 없음 — weld_segment 먼저")
        if self._last[segment]["weld"] is None:
            raise ToolError("용접이 중간에 멈춘 구간 — 사람 확인 필요")
        return self._inspect(segment, "INSPECT")

    def _inspect(self, i: int, step: str, **kw) -> dict:
        d = self._last[i]
        d["inspection"] = r = self._wf._inspect(self._seg(i), d["weld"])
        self._wf._log_inspection(step, i, d["weld"], r, **kw)
        n = self._repairs.get(i, 0)
        if (r.passed or n >= self.cfg.max_repairs) and not d.get("recorded"):
            d["recorded"] = True
            self.rec.log("RECORD", segment=i, final_pass=r.passed, repairs=n, length_mm=round(self._seg(i).length * 1000, 1))
        return {"passed": r.passed, "reasons": r.reasons, "path_rms_mm": round(r.path_rms_mm, 3),
                "repair_points": len(r.repair_points)}

    def _t_repair_segment(self, segment: int) -> dict:
        d = self._last.get(segment, {})
        r = d.get("inspection")
        if r is None:
            raise ToolError("검사 결과가 없음 — inspect_segment 먼저")
        if r.passed:
            return {"status": "not_needed", "message": "이미 합격한 구간"}
        n = self._repairs.get(segment, 0)
        if n >= self.cfg.max_repairs:
            return {"status": "limit", "message": f"보수 {n}회 초과 — 사람 판단 필요"}
        seg = self._ready_seg(segment)
        if not self._approved(f"구간 {segment} 보수 {n + 1}회차 승인? 결함 자리를 갈아내고 다시 용접. 사유: {'; '.join(r.reasons)}"):
            return {"status": "not_approved", "message": "사람 승인 없음 — 그라인딩·아크 시작 안 함"}
        self._repairs[segment] = n + 1
        self._last[segment] = {"weld": None}
        try:
            d["weld"] = self._wf._repair(segment, seg, d["weld"], r)
        except SeamNotFound as e:
            self.rec.log("SEAM_NOT_FOUND", segment=segment, reason=str(e))
            return {"status": "seam_not_found", "message": f"{e} — 사람 확인 필요"}
        self._last[segment] = d
        return {"status": "repaired", "attempt": n + 1, **self._inspect(segment, "REPAIR", attempt=n + 1)}

    def _approved(self, msg: str) -> bool:
        ok = self.approve_fn(msg) is True                       # True 가 아니면 모두 거절
        self.rec.log("APPROVAL", message=msg, approved=ok)
        return ok

    def _summary(self) -> dict:
        segs = {}
        for i, d in self._last.items():
            r = d.get("inspection")
            segs[i] = {"passed": None if r is None else r.passed, "repairs": self._repairs.get(i, 0), "interrupted": d["weld"] is None}
        return {"target": self._seam_id, "wps": None if self.wps is None else self.wps.wps_id,
                "evidence": self.wps_evidence, "segments": segs}

    def _t_report(self) -> dict:
        return {**self._summary(), "earlier_targets": self.history, "events": self.rec.summary()}


def _brief(d):
    """기록용으로 큰 객체를 빼고 요약."""
    if not isinstance(d, dict):
        return d
    return {k: v for k, v in d.items() if isinstance(v, (str, int, float, bool, list, dict, type(None)))}
