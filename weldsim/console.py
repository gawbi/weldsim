"""관제 화면 (STORYBOARD C-S1): 에이전트 실행 기록을 시간순으로 펼친다. Isaac 불필요.

    python3 -m weldsim.console logs/runs/agent_<날짜>.jsonl                # renders/C-S1.mp4
    ... --still 7.9 --out /tmp/x.png                                      # 그 시각 한 장

글자는 모두 기록에 있는 값이다. 가짜 응답으로 만든 기록(model 이 "fake")은 영상으로 만들지 않는다.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .hud import BASES, COLORS, FONT, load_events

ROOT = Path(__file__).resolve().parents[1]
FPS, SECONDS, HOLD = 30, 8.0, 1.6
BG, CARD, LINE, TEXT, DIM = (11, 15, 21), (20, 27, 36), (44, 56, 70), (232, 238, 244), (140, 156, 172)
NAMES = {"search_docs": "문서 검색", "list_targets": "대상 목록", "open_target": "대상 열기", "select_wps": "WPS 선택", "plan_segments": "자격 시험 · 구간 계획",
         "move_base": "로봇 이동", "weld_segment": "용접", "inspect_segment": "검사", "repair_segment": "보수", "report": "보고"}


STOPS = {"no_evidence": "근거 없음", "no_match": "맞는 절차서 없음", "all_rejected": "쓸 수 있는 절차서 없음", "not_approved": "승인 없음, 아크 안 켬",
         "limit": "보수 횟수 한도", "not_qualified": "자격 시험 불합격", "seam_not_found": "홈을 찾지 못함", "cannot_fill": "틈을 채울 수 없음"}


def outcome(tool: str, out: dict) -> tuple[str, str]:
    """도구 결과 한 줄. 반환: (글자, 색 이름)."""
    if "error" in out:
        return out["error"], "bad"
    st = out.get("status", "")
    if st in STOPS:
        return ": ".join([STOPS[st], *out.get("missing", [])]), "bad"
    text = {"search_docs": lambda: f"근거 {len(out['passages'])}건 · {out['queries'][0]}", "list_targets": lambda: f"{len(out['targets'])}곳" if "targets" in out else f"구역 {len(out['areas'])}개",
            "open_target": lambda: f"{out['area']} {out['seam_id']}", "select_wps": lambda: out["wps_id"],
            "plan_segments": lambda: f"{out['count']}구간 · 시험 RMS {out['qualify_rms_mm']:.2f} mm", "move_base": lambda: BASES.get(out.get("base"), ""),
            "weld_segment": lambda: f"{out['passes']}패스 · RMS {out['path_rms_mm']:.2f} mm",
            "inspect_segment": lambda: "합격" if out["passed"] else "불합격: " + (out["reasons"] or [""])[0],
            "repair_segment": lambda: f"{out.get('attempt', '')}회째 " + ("합격" if out.get("passed") else "불합격")}.get(tool, lambda: "")()
    return text, "bad" if out.get("passed") is False else "ok"


def story(events: list[dict]) -> dict:
    """화면에 올릴 항목만 추린다."""
    s = {"request": "", "steps": [], "evidence": [], "wps": None, "target": None, "answer": ""}
    for e in events:
        if e["step"] == "REQUEST":
            s["request"] = e["text"]
        elif e["step"] == "APPROVAL":
            s["steps"].append(("사람 승인", "승인" if e["approved"] else "거절", "ok" if e["approved"] else "bad", {}))
        elif e["step"] == "TOOL":
            text, color = outcome(e["tool"], e["result"])
            extra = {}
            if e["tool"] == "search_docs" and e["result"].get("passages"):
                extra["evidence"] = e["result"]["passages"][:3]
            if e["tool"] == "open_target" and "error" not in e["result"]:
                extra["target"] = e["result"]
            if e["tool"] == "select_wps" and e["result"].get("status") == "selected":
                extra["wps"] = e["result"]
            s["steps"].append((NAMES.get(e["tool"], e["tool"]), text, color, extra))
        elif e["step"] == "AGENT" and e.get("text") and e["stop_reason"] == "end_turn":
            s["answer"] = e["text"]
    return s


def frame(s: dict, t: float, size=(1920, 1080)) -> np.ndarray:
    from PIL import Image, ImageDraw, ImageFont
    W, H = size
    u = H / 1080
    im = Image.new("RGB", size, BG)
    d = ImageDraw.Draw(im)
    f = lambda kind, px: ImageFont.truetype(FONT.format(kind), int(px * u))              # noqa: E731
    big, mid, small, tiny = f("B", 46), f("B", 30), f("R", 27), f("R", 22)

    def fit(text, font, w):
        text = " ".join(str(text).split())
        while text and d.textlength(text, font) > w * u:
            text = text[:-2].rstrip("…") + "…"
        return text

    def put(x, y, text, font, color=TEXT, w=1e9):
        d.text((x * u, y * u), fit(text, font, w), color, font)

    def card(x, y, w, h, title):
        d.rounded_rectangle((x * u, y * u, (x + w) * u, (y + h) * u), 12 * u, fill=CARD, outline=LINE)
        put(x + 28, y + 22, title, tiny, DIM)

    n = len(s["steps"])
    first = 1.4                                                  # 지시가 먼저 나온다
    shown = int(np.clip((t - first) / (SECONDS - HOLD - first), 0, 1) * n + 1e-6) if t >= first else 0
    now = {}
    for _, _, _, extra in s["steps"][:shown]:
        now |= extra
    put(72, 44, "가상 제철소 용접 관제", mid)
    put(72, 88, "시뮬레이션 기록 재생 · 실제 시간과 다름", tiny, DIM)

    card(72, 140, 1776, 130, "작업 지시")
    put(100, 190, s["request"][:max(1, int(len(s["request"]) * min(1.0, t / 1.0)))], big)

    card(72, 300, 860, 708, "에이전트")
    rows = s["steps"][:shown][-11:]
    for k, (name, text, color, _) in enumerate(rows):
        y = 362 + 57 * k
        d.ellipse((100 * u, (y + 11) * u, 114 * u, (y + 25) * u), fill=COLORS[color])
        put(134, y, name, small)
        put(420, y, text, small, COLORS[color] if color == "bad" else DIM, 480)

    card(962, 300, 886, 310, "근거 문서")
    for k, p in enumerate(now.get("evidence", [])):
        put(990, 356 + 80 * k, p["source"].split("#")[0], small)
        put(990, 392 + 80 * k, p["text"].split("\n", 1)[-1], tiny, DIM, 830)
    if not any("wps" in x for *_, x in s["steps"]):              # 용접 조건을 고르지 못하고 멈춘 실행: 빈 칸 대신 에이전트의 답
        card(962, 640, 886, 368, "에이전트의 답")
        if shown == n:
            y = 692
            for para in s["answer"].replace("**", "").replace("- ", "· ").split("\n"):
                while para and y < 970:
                    k = next((i for i in range(1, len(para) + 1) if d.textlength(para[:i], tiny) > 830 * u), len(para) + 1) - 1
                    if k < len(para) and " " in para[:k]:        # 낱말 중간에서 끊지 않는다
                        k = para[:k].rindex(" ") + 1
                    put(990, y, para[:k], tiny)
                    para, y = para[k:], y + 34
                y += 8 if para == "" else 0
        return np.asarray(im)
    card(962, 640, 430, 368, "용접 조건")
    if w := now.get("wps"):
        put(990, 696, w["wps_id"], big, COLORS["weld"])
        put(990, 766, f"기준 입열량 {w['heat_input_kj_mm']:.2f} kJ/mm", small)
        for k, e in enumerate(dict.fromkeys(x["source"].split("#")[0] for x in w["evidence"][:4])):
            put(990, 826 + 36 * k, f"근거 {e}", tiny, DIM, 380)
    card(1418, 640, 430, 368, "배정")
    if g := now.get("target"):
        put(1446, 696, BASES.get(g["robot"], g["robot"]), big, COLORS["ok"], 380)
        for k, x in enumerate((f"{g['area']} {g['seam_id']}", f"{g['position']} · {g['base_metal']} · {g['thickness_mm']:g} mm", f"길이 {g['length_mm']} mm")):
            put(1446, 766 + 42 * k, x, small, w=380)
    return np.asarray(im)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--still", type=float)
    ap.add_argument("--out", default=str(ROOT / "renders" / "C-S1.mp4"))
    a = ap.parse_args()
    events = load_events(a.log)
    s = story(events)
    if a.still is not None:
        from PIL import Image
        Image.fromarray(frame(s, a.still)).save(a.out)
        return
    if any(e.get("model") == "fake" for e in events):
        raise SystemExit("가짜 응답으로 만든 기록은 영상으로 만들지 않습니다. 실제 실행 기록을 주세요.")
    from .isaac.camera import VideoWriter
    v = VideoWriter(a.out, (1920, 1080), FPS)
    for k in range(round(SECONDS * FPS)):
        v.add(frame(s, k / FPS))
    v.close()
    print("저장:", a.out, v.frames, "프레임")


if __name__ == "__main__":
    main()
