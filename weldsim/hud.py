"""화면 글자: 기록(WeldRecord jsonl)과 테이크에서 읽은 값만 그린다.

lines_at() 이 그 시각에 보일 글자를 정하고, 글자마다 어느 기록에서 왔는지(event 번호, 항목)를 같이 돌려준다.
shots.py 는 그린 값을 renders/<컷>.hud.jsonl 에 남기고, scripts/check_hud.py 가 기록과 대조한다.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .executor import GRIND

FONT = "/usr/share/fonts/truetype/nanum/NanumSquare{}.ttf"
COLORS = {"weld": (120, 190, 255), "bad": (255, 88, 64), "grind": (255, 170, 40), "ok": (90, 220, 120), "move": (200, 205, 210)}
BASES = {"fixed": "고정", "amr": "AMR", "quadruped": "로봇개", "spider": "자석발 스파이더", "vacuum": "진공발 스파이더", "rail": "레일"}      # rail: 레일을 쓰던 옛 기록용
KINDS = {"porosity": "기공", "undercut": "언더컷", "lack_of_fusion": "융합불량", "crack": "균열", "excess_reinforcement": "과대 덧살"}


def load_events(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def lines_at(events: list[dict], t: float, arc_pass: int, hold_s: float = 2.0) -> dict:
    """시각 t(시뮬) 의 상태. 반환: {state, title, detail, used: [(기록 번호, 항목, 값)]}. hold_s: 불합격 판정을 보여 주는 시간."""
    past = [(i, e) for i, e in enumerate(events) if e.get("sim_t", -1.0) <= t + 1e-6]
    last = {e["step"]: (i, e) for i, e in past}
    verdict = max((last[k] for k in ("INSPECT", "REPAIR") if k in last), default=None, key=lambda x: x[0])
    settle = last.get("SETTLE")
    fresh = verdict is not None and (settle is None or verdict[0] > settle[0])        # 지금 이 구간의 판정인가
    repairing = fresh and not verdict[1]["passed"]
    reworking = repairing and "GRIND" in last and last["GRIND"][0] > verdict[0]          # 갈아낸 뒤 다시 채우는 중 (패스 사이 포함)
    used = []

    def take(item, key, fmt):
        used.append((item[0], key, item[1][key]))
        return fmt(item[1][key])
    planned = last.get("FILL_PLAN") if settle and "FILL_PLAN" in last and last["FILL_PLAN"][0] > settle[0] else None       # 이 구간의 틈을 재고 세운 계획
    level = last.get("LEVEL") if planned and "LEVEL" in last and last["LEVEL"][0] > planned[0] else None       # 마지막 층 앞에서 다시 잰 높이
    span = lambda key: f"{take(level, key, lambda v: f'{min(v):.1f}~{max(v):.1f}')} mm"      # noqa: E731
    gap = lambda: f"틈 {take(planned, 'gap_min_mm', '{:.1f}'.format)}~{take(planned, 'gap_max_mm', '{:.1f}'.format)} mm"      # noqa: E731
    if arc_pass == GRIND:
        # GRIND 기록은 끝난 뒤에 남으므로 다음 것을 본다
        nxt = next(((i, e) for i, e in enumerate(events) if e["step"] == "GRIND" and e.get("sim_t", 0) > t - 1e-6), None)
        detail = "" if nxt is None else f"{take(nxt, 'from_mm', '{:.0f}'.format)}~{take(nxt, 'to_mm', '{:.0f}'.format)} mm 구간을 홈 바닥까지"
        return {"state": "grind", "title": "그라인딩", "detail": detail, "used": used}
    if arc_pass >= 0 or reworking:
        nxt = next(((i, e) for i, e in enumerate(events) if e["step"] == "WELD" and e.get("sim_t", 0) > t - 1e-6), None)
        detail = "" if nxt is None else f"{take(nxt, 'pass_index', lambda v: v + 1)}번째 패스 · {take(nxt, 'length_mm', '{:.0f}'.format)} mm"
        if nxt is not None and planned:
            detail = f"{take(level or planned, 'passes', '{}'.format)}패스 중 " + detail + " · " + gap()
        return {"state": "weld", "title": "재용접" if repairing else "용접", "detail": detail, "used": used}
    if repairing and t > verdict[1]["sim_t"] + hold_s and len(past) < len(events) and events[len(past)]["step"] == "GRIND":
        return {"state": "grind", "title": "그라인딩", "detail": "팔 이동", "used": []}      # 갈러 가는 중, 갈고 나서 기록이 남기 전
    if fresh:
        ok = take(verdict, "passed", bool)
        if ok:
            return {"state": "ok", "title": "검사 합격", "detail": f"경로 RMS {take(verdict, 'rms_mm', '{:.2f}'.format)} mm", "used": used}
        return {"state": "bad", "title": "검사 불합격", "detail": take(verdict, "reasons", lambda v: v[0] if v else ""), "used": used}
    if level:
        more = level[1]["passes"] != planned[1]["passes"]
        return {"state": "weld", "title": "계획 변경" if more else "높이 확인", "detail": f"잰 높이 {span('level_mm')}, 계획 {span('planned_mm')} → {take(level, 'passes', '{}'.format)}패스", "used": used}
    if planned and past[-1][1]["step"] == "WELD" and len(past) < len(events) and events[len(past)]["step"] == "LEVEL":
        where = "마지막 층" if events[len(past)].get("before_pass", planned[1]["passes"] - 1) == planned[1]["passes"] - 1 else "다음 층"
        return {"state": "move", "title": "높이 다시 재기", "detail": f"{where} 앞에서 아크를 끄고 훑는 중", "used": []}
    if planned:
        return {"state": "weld", "title": "틈에 맞춘 계획", "detail": f"{gap()} → {take(planned, 'passes', '{}'.format)}패스", "used": used}
    if settle and len(past) < len(events) and events[len(past)]["step"] == "FILL_PLAN":
        return {"state": "move", "title": "틈 재기", "detail": "아크를 끄고 레이저로 훑는 중", "used": []}
    return {"state": "move", "title": "이동 · 정렬", "detail": "", "used": []}


def draw(img: np.ndarray, line: dict, header: str = "") -> np.ndarray:
    """왼쪽 아래에 상태 한 묶음."""
    from PIL import Image, ImageDraw, ImageFont
    H = img.shape[0]
    u = H / 1080
    im = Image.fromarray(img).convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    f = lambda kind, px: ImageFont.truetype(FONT.format(kind), int(px * u))              # noqa: E731
    big, small, tiny = f("B", 44), f("R", 27), f("R", 22)
    x, y = 72 * u, H - 176 * u
    w = max(d.textlength(line["title"], big), d.textlength(line["detail"], small), d.textlength(header, tiny)) + 64 * u
    d.rounded_rectangle((x - 28 * u, y - 48 * u, x + w, y + 104 * u), 10 * u, fill=(8, 10, 13, 165))
    c = COLORS[line["state"]]
    d.rounded_rectangle((x - 28 * u, y - 48 * u, x - 21 * u, y + 104 * u), 3 * u, fill=(*c, 255))
    d.text((x, y - 34 * u), header, (190, 196, 202, 255), tiny)
    d.text((x, y - 4 * u), line["title"], (*c, 255), big)
    d.text((x, y + 54 * u), line["detail"], (235, 238, 240, 255), small)
    return np.asarray(Image.alpha_composite(im, ov).convert("RGB"))


def tag(img: np.ndarray, text: str) -> np.ndarray:
    """오른쪽 위 구석의 작은 표기 (시뮬레이션이 아닌 컷의 "연출")."""
    from PIL import Image, ImageDraw, ImageFont
    H, W = img.shape[:2]
    u = H / 1080
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im, "RGBA")
    f = ImageFont.truetype(FONT.format("B"), int(26 * u))
    w = d.textlength(text, f)
    x, y = W - 60 * u - w, 48 * u
    d.rounded_rectangle((x - 16 * u, y - 9 * u, x + w + 16 * u, y + 37 * u), 6 * u, fill=(8, 10, 13, 150), outline=(255, 255, 255, 120))
    d.text((x, y), text, (255, 255, 255, 230), f)
    return np.asarray(im)


def label(img: np.ndarray, text: str, x: float) -> np.ndarray:
    """나눈 화면의 이름표. x: 그 화면의 왼쪽 끝 (0~1)."""
    from PIL import Image, ImageDraw, ImageFont
    H, W = img.shape[:2]
    u = H / 1080
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im, "RGBA")
    f = ImageFont.truetype(FONT.format("B"), int(34 * u))
    x0, y0 = x * W + 44 * u, 44 * u
    d.rounded_rectangle((x0 - 18 * u, y0 - 10 * u, x0 + d.textlength(text, f) + 18 * u, y0 + 48 * u), 6 * u, fill=(8, 10, 13, 165))
    d.text((x0, y0), text, (255, 255, 255, 240), f)
    return np.asarray(im)


def box(img: np.ndarray, rect, text: str) -> np.ndarray:
    """붉은 네모와 이름. rect: (왼쪽, 위, 오른쪽, 아래) [px]."""
    from PIL import Image, ImageDraw, ImageFont
    u = img.shape[0] / 1080
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im, "RGBA")
    f = ImageFont.truetype(FONT.format("B"), int(30 * u))
    x0, y0, x1, y1 = map(float, rect)
    c = COLORS["bad"]
    d.rectangle((x0, y0, x1, y1), outline=(*c, 255), width=max(2, int(4 * u)))
    d.rectangle((x0 - 2 * u, y0 - 44 * u, x0 + d.textlength(text, f) + 20 * u, y0), fill=(*c, 235))
    d.text((x0 + 8 * u, y0 - 40 * u), text, (255, 255, 255, 255), f)
    return np.asarray(im)


def _heat(score, limit: float) -> np.ndarray:
    """점수 → 색 (N,3): 정상은 청록, 한계를 넘으면 빨강."""
    k = np.clip(np.asarray(score) / limit, 0, 1)[:, None] ** 3
    return np.where(np.asarray(score)[:, None] > limit, COLORS["bad"], (1 - k) * [40, 200, 220] + k * [250, 210, 70]).astype(int)


def scan_paint(img: np.ndarray, edge: np.ndarray, score: np.ndarray, limit: float, done: float) -> np.ndarray:
    """비드 위에 검사 AI 의 점수를 색으로 얹는다. edge: 행마다 비드 양쪽의 화면 위치 (N,2,2). done: 훑은 비율."""
    from PIL import Image, ImageDraw
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im, "RGBA")
    m, c = int(done * (len(score) - 1)), _heat(score, limit)
    for i in range(m):
        if not np.isfinite(edge[i:i + 2]).all():              # 카메라 뒤로 지나간 자리
            continue
        hot = score[i] > limit
        d.polygon([*map(tuple, edge[i]), *map(tuple, edge[i + 1][::-1])], fill=(*c[i], 170 if hot else 62))
    if done < 1:
        d.line([*map(tuple, edge[m])], fill=(255, 255, 255, 255), width=max(2, round(4 * img.shape[0] / 1080)))
    return np.asarray(im)


def scan_strip(img: np.ndarray, z: np.ndarray, score: np.ndarray, limit: float, done: float) -> np.ndarray:
    """오른쪽 아래: 모의 측정한 높이 지도(위)와 정상과의 차이 곡선(아래)."""
    from PIL import Image, ImageDraw, ImageFont
    H, W = img.shape[:2]
    u = H / 1080
    w, h1, h2 = int(760 * u), int(92 * u), int(120 * u)
    x0, y0 = W - w - int(60 * u), H - int(330 * u)
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im, "RGBA")
    f = ImageFont.truetype(FONT.format("R"), int(22 * u))
    d.rounded_rectangle((x0 - 20 * u, y0 - 50 * u, x0 + w + 20 * u, y0 + h1 + h2 + 56 * u), 10 * u, fill=(8, 10, 13, 175))
    d.text((x0, y0 - 36 * u), "줄 레이저 높이 지도 (모의 측정)", (190, 196, 202, 255), f)
    core = z[:, z.shape[1] // 2 - 8:z.shape[1] // 2 + 9]                             # 가운데 8 mm
    lo, hi = np.percentile(core, [0.5, 99.5])
    g = (np.clip((core.T - lo) / (hi - lo), 0, 1) * 215 + 20).astype(np.uint8)
    g[:, int(done * g.shape[1]):] = 24
    im.paste(Image.fromarray(g).resize((w, h1), Image.BILINEAR), (x0, y0))
    top = max(score.max(), limit) * 1.15
    X, Yp = x0 + np.linspace(0, w, len(score)), y0 + h1 + 14 * u + h2 * (1 - score / top)
    m, c = int(done * (len(score) - 1)), _heat(score, limit)
    for i in range(m):
        d.line((X[i], Yp[i], X[i + 1], Yp[i + 1]), fill=(*c[max(i, i + 1 if score[i + 1] > score[i] else i)], 255), width=max(2, round(3 * u)))
    yl = y0 + h1 + 14 * u + h2 * (1 - limit / top)
    d.line((x0, yl, x0 + w, yl), fill=(255, 255, 255, 130), width=max(1, round(1.5 * u)))
    d.text((x0, y0 + h1 + h2 + 20 * u), f"정상과의 차이 [mm] · 흰 선 = 한계 {limit:.2f}", (190, 196, 202, 255), f)
    return np.asarray(im)


def fill_panel(img: np.ndarray, plan: dict, at_mm: float, groove, tops: list[float], now_mm: float | None = None, scanning: bool = False, graph=None, laid: bool = False) -> np.ndarray:
    """오른쪽 아래: 지금 자리의 홈 단면(왼쪽)과 레이저로 잰 틈 곡선(오른쪽).

    plan: FILL_PLAN 기록. groove: at_mm 자리에서 잰 홈. tops: 끝난 층마다의 윗면 높이 [mm]. now_mm: 쌓고 있는 층의 윗면. scanning: 훑는 중이라 곡선을 at_mm 까지만 그린다."""
    # graph: 틈 곡선 대신 그릴 것 (제목, 아래 끝, 위 끝, 눈금 간격, [(이름, 값들, 색)]). 값들은 plan["s_mm"] 자리의 것이고, 점은 마지막 곡선을 따라간다. laid: tops 가 계획이 아니라 실제로 쌓인 높이인가
    from PIL import Image, ImageDraw, ImageFont
    H, W = img.shape[:2]
    u = H / 1080
    w, h, sec = int(860 * u), int(210 * u), int(300 * u)
    x0, y0 = W - w - int(60 * u), H - int(330 * u)
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im, "RGBA")
    f, gray = ImageFont.truetype(FONT.format("R"), int(22 * u)), (190, 196, 202, 255)
    d.rounded_rectangle((x0 - 20 * u, y0 - 50 * u, x0 + w + 20 * u, y0 + h + 56 * u), 10 * u, fill=(8, 10, 13, 175))
    k, cx, base = h / (groove.depth_mm + 5.0), x0 + sec / 2, y0 + h - 16 * u             # 단면: 가로·세로 같은 배율
    half = lambda z: groove.width(min(z, groove.depth_mm)) / 2 * k                        # noqa: E731
    at = lambda sg, z: (cx + sg * half(z), base - z * k)                                  # noqa: E731
    for sg in (-1, 1):
        edge = cx + sg * sec / 2
        d.polygon([(edge, base), at(sg, 0.0), at(sg, groove.depth_mm), (edge, base - groove.depth_mm * k)], fill=(112, 122, 134, 255))
    d.rectangle((cx - sec / 4, base + 2 * u, cx + sec / 4, base + 12 * u), fill=(226, 221, 206, 255))             # 세라믹 받침
    low = 0.0
    for j, z in enumerate([*tops, *([] if now_mm is None else [now_mm])]):
        hot = j == len(tops)
        zs = np.linspace(low, z, 8)
        d.polygon([at(-1, q) for q in zs] + [at(1, q) for q in zs[::-1]], fill=(255, 196, 92, 255) if hot else (176 - 22 * (j % 2), 104 - 14 * (j % 2), 62, 255))
        low = z
    d.text((x0, y0 - 36 * u), ("쌓인 층 (지금 자리 단면)" if laid else "계획한 층 (지금 자리 단면)") if low else "잰 홈 (지금 자리 단면)", gray, f)
    title, lo, hi, step, curves = graph or ("레이저로 잰 틈 [mm]", 0, 8, 2, [("", plan["gap_mm"], COLORS["weld"])])
    gx, gw = x0 + sec + 70 * u, w - sec - 70 * u
    s = np.array(plan["s_mm"])
    X, Y = lambda v: gx + gw * v / s[-1], lambda v: y0 + h * (1 - (v - lo) / (hi - lo))                # noqa: E731
    for v in range(lo, hi + 1, step):
        d.line((gx, Y(v), gx + gw, Y(v)), fill=(255, 255, 255, 45), width=1)
        d.text((gx - 26 * u - 12 * u * (v > 9), Y(v) - 13 * u), str(v), gray, f)
    end = len(s) if not scanning else int(np.searchsorted(s, at_mm, side="right"))
    for k, (name, g, color) in enumerate(curves):
        n = end if k == len(curves) - 1 else len(s)                   # 훑는 중에는 재고 있는 곡선(마지막)만 자라난다
        if n > 1:
            d.line([(X(a), Y(b)) for a, b in zip(s[:n], g[:n])], fill=(*color, 255), width=max(2, round(4 * u)), joint="curve")
        if name and n == len(s):
            d.text((gx + gw - 6 * u, Y(g[-1]) - 32 * u), name, (*color, 255), f, anchor="ra")
    q, r = (X(np.clip(at_mm, 0, s[-1])), Y(np.interp(at_mm, s, g))), 8 * u
    d.ellipse((q[0] - r, q[1] - r, q[0] + r, q[1] + r), fill=(255, 196, 92, 255))
    d.text((gx, y0 - 36 * u), title, gray, f)
    d.text((gx, y0 + h + 14 * u), f"이음 위치 0~{s[-1]:.0f} mm", gray, f)
    return np.asarray(im)


# 누적 수치 화면에 나가는 항목: (이름, stats.plant_totals 의 키, 글자 모양, 단위)
TOTALS = [("누적 용접 연장", "weld_km", "{:.3f}", "km"), ("가동 로봇", "robots_active", "{:d}", "대"),
          ("완료 구간", "segments_done", "{:,d}", "곳"), ("보수", "repairs", "{:,d}", "회")]


def totals(img: np.ndarray, row: dict) -> np.ndarray:
    """아래쪽에 누적 수치 네 개와 공정률."""
    from PIL import Image, ImageDraw, ImageFont
    H, W = img.shape[:2]
    u = H / 1080
    im = Image.fromarray(img).convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    f = lambda kind, px: ImageFont.truetype(FONT.format(kind), int(px * u))              # noqa: E731
    big, unit, small = f("B", 66), f("R", 28), f("R", 25)
    y0, pad = H - 250 * u, 96 * u
    for k in range(int(250 * u)):                                # 아래로 갈수록 어두워지는 띠
        d.line((0, y0 + k, W, y0 + k), fill=(5, 8, 12, int(200 * (k / (250 * u)) ** 0.7)))
    cell = (W - 2 * pad) / len(TOTALS)
    for i, (name, key, shape, un) in enumerate(TOTALS):
        x, text = pad + i * cell, shape.format(row[key])
        d.text((x, y0 + 66 * u), name, (176, 190, 204, 255), small)
        d.text((x, y0 + 98 * u), text, (255, 255, 255, 255), big)
        d.text((x + d.textlength(text, big) + 10 * u, y0 + 132 * u), un, (176, 190, 204, 255), unit)
    p = min(max(row["progress"], 0.0), 1.0)
    d.rectangle((pad, y0 + 200 * u, W - pad, y0 + 203 * u), fill=(255, 255, 255, 60))
    d.rectangle((pad, y0 + 200 * u, pad + (W - 2 * pad) * p, y0 + 203 * u), fill=(120, 190, 255, 255))
    d.text((pad, y0 + 212 * u), f"공정률 {p:.0%} · 가상 단지 시뮬레이션 기록 합계", (176, 190, 204, 255), f("R", 20))
    return np.asarray(Image.alpha_composite(im, ov).convert("RGB"))


# 시연영상: 단계 줄과 실행 기록 패널. 기록은 일이 끝날 때 남으므로 지금 하는 일은 '다음에 올 기록'이다
STEPS = ["WPS", "자격", "이동", "용접", "검사", "보수", "기록"]
PANEL_KEYS = {"WPS_CHECK": ("wps_id", "base_metal", "position", "ok"), "PQR": ("chosen",), "SITE": ("shift_mm",),
              "QUALIFY": ("ok", "rms_mm", "tol_mm", "offset_lateral_mm", "offset_normal_mm"), "MOVE_BASE": ("base", "target", "issues"),
              "SETTLE": ("segment", "ok"), "WELD": ("pass_index", "length_mm", "rms_mm", "path"), "GRIND": ("from_mm", "to_mm", "strokes"),
              "INSPECT": ("passed", "reasons", "rms_mm", "max_mm"), "REPAIR": ("attempt", "passed", "reasons", "rms_mm"),
              "RECORD": ("segment", "final_pass", "repairs"), "ABORT": ("reason",), "SEAM_NOT_FOUND": ("reason",)}


def activity(events: list[dict], t: float, arc_pass: int, hold_s: float = 2.0) -> dict:
    """lines_at 에 단계 이름(step)을 더하고, 자격 시험과 판정 뒤의 이동을 구분한다."""
    past = [e for e in events if e.get("sim_t", -1.0) <= t + 1e-6]
    nxt = events[len(past)]["step"] if len(past) < len(events) else None
    line = lines_at(events, t, arc_pass, hold_s)
    if not past:
        return {**line, "title": "WPS 확인", "step": "WPS"}
    if nxt == "QUALIFY":
        return {"state": "move", "title": "로봇 자격 시험", "detail": "아크 없이 용접선 따라가기", "used": [], "step": "자격"}
    if line["state"] == "ok" and nxt == "MOVE_BASE" and t > past[-1]["sim_t"] + hold_s:
        return {"state": "move", "title": "다음 구간으로 이동", "detail": "", "used": [], "step": "이동"}
    if line["state"] == "move" and nxt == "WELD":
        return {"state": "move", "title": "팔 정렬", "detail": "용접 시작 자리로", "used": [], "step": "용접"}
    step = {"ok": "기록", "bad": "검사", "grind": "보수", "move": "이동"}.get(line["state"], "보수" if line["title"] == "재용접" else "용접")
    return {**line, "step": step}


def _short(v) -> str:
    if isinstance(v, bool) or v is None:
        return str(v).lower()
    if isinstance(v, float):
        return f"{v:.3f}".rstrip("0").rstrip(".")
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_short(x) for x in v) + "]"
    if isinstance(v, dict):
        return " ".join(f"{k}={_short(x)}" for k, x in v.items())
    return str(v)


def log_panel(img: np.ndarray, events: list[dict], t: float, step: str, source: str, live: str = "") -> np.ndarray:
    """화면 가운데 2/3 + 오른쪽 1/3 에 그 시각까지 남은 기록(jsonl)을 그대로 흘린다. live: 테이크에서 바로 잰 값 한 줄."""
    from PIL import Image, ImageDraw, ImageFont
    H, W = img.shape[:2]
    u, q = H / 1080, W // 6
    im = Image.fromarray(np.hstack([img[:, q:W - q], np.full((H, 2 * q, 3), (13, 16, 20), np.uint8)]))
    d = ImageDraw.Draw(im, "RGBA")
    f = lambda kind, px: ImageFont.truetype(FONT.format(kind), int(px * u))              # noqa: E731
    mono, bold = ImageFont.truetype("/usr/share/fonts/truetype/nanum/NanumGothicCoding.ttf", int(21 * u)), f("B", 25)
    x = 44 * u
    for name in STEPS:                                           # 위쪽 단계 줄
        w = d.textlength(name, bold) + 34 * u
        on = name == step
        d.rounded_rectangle((x, 40 * u, x + w, 84 * u), 6 * u, fill=(120, 190, 255, 235) if on else (8, 10, 13, 150))
        d.text((x + 17 * u, 47 * u), name, (8, 12, 18, 255) if on else (205, 211, 217, 255), bold)
        x += w + 10 * u
    x0, right = W - 2 * q + 30 * u, W - 26 * u
    d.text((x0, 34 * u), f"시뮬 시각 {max(t, 0.0):6.1f} s", (255, 255, 255, 255), f("B", 34))
    d.text((x0, 82 * u), "Isaac Sim 물리 실행 기록 재생", (150, 160, 170, 255), f("R", 21))
    d.text((x0, 110 * u), source, (110, 120, 130, 255), ImageFont.truetype("/usr/share/fonts/truetype/nanum/NanumGothicCoding.ttf", int(17 * u)))
    rows = []
    for e in events:
        if e.get("sim_t", -1.0) > t + 1e-6:
            break
        bad = e.get("passed") is False or e.get("ok") is False or e.get("final_pass") is False or e["step"] in ("ABORT", "SEAM_NOT_FOUND")
        good = e.get("passed") or e.get("final_pass")
        rows.append((f"{e['sim_t']:7.1f}  {e['step']}", COLORS["bad"] if bad else COLORS["ok"] if good else COLORS["weld"]))
        text = ""
        for k in PANEL_KEYS.get(e["step"], ()):
            if k not in e or e[k] in ([], ""):
                continue
            for word in f"{k}={_short(e[k])}".split(" "):
                if text and d.textlength(f"         {text} {word}", mono) > right - x0:
                    rows.append((f"         {text}", (196, 202, 208)))
                    text = ""
                text = f"{text} {word}".strip()
        if text:
            rows.append((f"         {text}", (196, 202, 208)))
    top, step_y = 160 * u, 29 * u
    n = int((H - (110 if live else 40) * u - top) / step_y)
    for i, (text, c) in enumerate(rows[-n:]):
        d.text((x0, top + i * step_y), text, (*c, 255), mono)
    if live:
        d.line((x0, H - 92 * u, right, H - 92 * u), fill=(255, 255, 255, 50))
        d.text((x0, H - 74 * u), live, (255, 255, 255, 255), f("B", 28))
    return np.asarray(im)
