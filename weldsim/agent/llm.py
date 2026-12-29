"""Claude 로 WeldToolbox 를 모는 에이전트.

    python -m weldsim.agent.llm "고로 2구역 수직 이음 진행해"

LLM 은 도구만 부른다. 실행·검증은 도구 코드가 하고, 아크를 켤 때마다 사람이 콘솔에서 승인한다.
대화·도구 호출·승인·근거 문서는 logs/runs/agent_*.jsonl 에 남는다. 필요: pip install anthropic, `ant auth login` 또는 ANTHROPIC_API_KEY.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Callable

from ..records import _jsonable
from .tools import WeldToolbox

ROOT = Path(__file__).resolve().parents[2]
MODEL = "claude-opus-5-5"
MAX_TURNS = 80                 # 구간 하나에 도구 7~8번. 끝나지 않는 반복을 막는 한도
SYSTEM = """너는 건설현장 용접 로봇의 작업 관리자다. 도구만으로 일한다. 한국어로 짧게 답한다.

작업 지시를 받으면:
1. search_docs 로 지시가 가리키는 구역·이음 종류와 용접 근거(WPS, 검사 기준)를 찾는다. 재질·자세처럼 꼭 맞아야 하는 조건은 required 에 넣는다.
2. list_targets 로 지금 용접할 수 있는 이음을 보고 open_target 으로 하나를 연다. 여러 개면 목록 순서대로 하나씩 한다.
3. select_wps → plan_segments → 구간마다 move_base → weld_segment → inspect_segment. 불합격이면 repair_segment.
4. 끝나면 report 로 확인하고, 이음마다 합격 여부·경로 오차·보수 횟수와 근거 문서를 정리해 보고한다.

지킬 것:
- 용접 조건·합격 기준·규격을 묻는 말에는 search_docs 로 찾은 내용만 답하고 출처(source)를 붙인다.
- search_docs 가 no_evidence 거나 select_wps 가 no_match·all_rejected 면 그 작업은 하지 않는다. 무엇이 없는지 말하고 사람에게 묻는다. 비슷한 WPS 나 일반 지식으로 대신하지 않는다.
- not_approved, limit, not_qualified, cannot_stand, seam_not_found 가 나오면 같은 일을 다시 시도하지 말고 멈춰서 보고한다.
- 숫자는 도구 결과에 있는 것만 쓴다."""


def run_agent(client, box: WeldToolbox, request: str, say: Callable[[str], None] = print, model: str = MODEL) -> str:
    """지시 하나를 끝까지 처리하고 마지막 답을 돌려준다."""
    tools = [{**t, "strict": True, "input_schema": {**t["input_schema"], "additionalProperties": False}} for t in box.specs()]
    messages = [{"role": "user", "content": request}]
    box.rec.log("REQUEST", text=request, model=model)
    for _ in range(MAX_TURNS):
        r = client.beta.messages.create(
            model=model, max_tokens=16000, system=SYSTEM, tools=tools, messages=messages,
            output_config={"effort": "high"}, cache_control={"type": "ephemeral"},
            betas=["server-side-fallback-2026-07-01"], fallbacks="default")       # 안전 분류기가 거절하면 다른 Claude 모델이 이어받는다
        text = "\n".join(b.text for b in r.content if b.type == "text")
        calls = [b for b in r.content if b.type == "tool_use"]
        box.rec.log("AGENT", text=text, stop_reason=r.stop_reason, model=r.model,
                    tokens={"in": r.usage.input_tokens, "out": r.usage.output_tokens,
                            "cache_write": getattr(r.usage, "cache_creation_input_tokens", 0) or 0, "cache_read": getattr(r.usage, "cache_read_input_tokens", 0) or 0})
        if text:
            say(text)
        if r.stop_reason != "tool_use":                     # max_tokens 로 잘린 도구 호출은 실행하지 않는다
            return text if r.stop_reason == "end_turn" else f"{text}\n[중단: {r.stop_reason}]"
        messages.append({"role": "assistant", "content": r.content})
        results = []
        for c in calls:                                     # 로봇은 하나라 순서대로
            out = box.call(c.name, c.input)
            say(f"  · {c.name}({json.dumps(c.input, ensure_ascii=False)}) → {out.get('status') or out.get('error') or 'ok'}")
            results.append({"type": "tool_result", "tool_use_id": c.id, "is_error": "error" in out,
                            "content": json.dumps(out, ensure_ascii=False, default=_jsonable)})
        messages.append({"role": "user", "content": results})
    box.rec.log("AGENT", text="", stop_reason="turn_limit")
    return f"[중단: 도구 호출 {MAX_TURNS}회 초과]"


def ask_person(msg: str) -> bool:
    return input(f"\n[승인 요청] {msg}\n  진행하려면 y: ").strip().lower() == "y"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("request")
    ap.add_argument("--progress", type=float, default=0.25, help="현장 진척 (0~1). 지금 용접할 수 있는 이음이 달라진다")
    ap.add_argument("--rag-url", default=None, help="AutoRAG 서버 주소 (없으면 오프라인 키워드 검색)")
    ap.add_argument("--model", default=MODEL)
    a = ap.parse_args()
    import anthropic

    from ..records import WeldRecord
    from ..site.targets import SiteTargets
    from .retrieval import AutoRAGRetriever, KeywordRetriever
    log = ROOT / "logs" / "runs" / f"agent_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    docs = AutoRAGRetriever(api_url=a.rag_url) if a.rag_url else KeywordRetriever.from_dir(ROOT / "docs" / "corpus", ("*.md",))
    box = WeldToolbox(None, None, None, docs, ROOT / "config" / "wps", approve_fn=ask_person, record=WeldRecord(log), targets=SiteTargets(a.progress))
    try:
        run_agent(anthropic.Anthropic(), box, a.request, model=a.model)
    except anthropic.APIConnectionError as e:
        raise SystemExit(f"Claude API 에 연결하지 못함: {e}")
    except anthropic.APIStatusError as e:
        raise SystemExit(f"Claude API 오류 {e.status_code}: {e.message}")
    finally:
        print("기록:", log)


if __name__ == "__main__":
    main()
