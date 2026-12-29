"""틈에 맞춘 다층 용접 계획: 레이저로 잰 루트 간격 → 패스 수와 자리마다의 속도·위빙 폭.

학습 모델이 아니라 정해진 규칙이다. 홈 단면적을 계산해 다 채우되, WPS 가 허용한 패스 수·입열량 안에서만 고른다.
전류·전압·와이어 송급은 WPS(PQR 이 고른 값) 그대로 두고 진행 속도로 채우는 양을 맞춘다 → 틈이 넓은 자리는 천천히, 좁은 자리는 빨리.
패스마다 무엇을 얼마나 채우는지는 bead.pass_area / pass_motion 이 잰 틈에서 계산한다.

큰 틈의 첫 층은 바닥에 세라믹 받침을 댄 것으로 본다 (없으면 쇳물이 흘러내린다). 쇳물의 흐름과 용입은 계산하지 않는다.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .bead import bead_cross_section, pass_motion
from .wps import WPS

STEP_MM = 10.0                    # 이 간격마다 틈을 하나씩 정한다


class CannotFill(RuntimeError):
    """WPS 가 허용한 범위 안에서는 홈을 채울 수 없음 → 용접하지 않고 사람에게 넘긴다."""


def profile(s_mm: np.ndarray, gap_mm: np.ndarray, length_mm: float) -> list[list[float]]:
    """잰 값들 (위치, 틈) → STEP_MM 마다의 중앙값. 못 본 앞부분은 (레이저가 토치보다 앞을 본다) 처음 60 mm 의 기울기로 잇는다."""
    s_mm, gap_mm = np.asarray(s_mm, float), np.asarray(gap_mm, float)
    at = np.linspace(0.0, length_mm, max(2, round(length_mm / STEP_MM) + 1))
    near = [gap_mm[np.abs(s_mm - x) <= STEP_MM] for x in at]
    seen = np.array([len(g) >= 3 for g in near])
    if not seen.any() or np.diff(np.flatnonzero(np.r_[True, seen[np.argmax(seen):], True])).max() > 3:       # 앞부분 말고 중간이 비면 짐작하지 않는다
        raise CannotFill("레이저가 틈을 재지 못한 자리가 있음 — 사람이 확인해야 함")
    g = np.array([np.median(v) if ok else np.nan for v, ok in zip(near, seen)])
    k = np.flatnonzero(seen)
    head = k[at[k] <= at[k[0]] + 60.0]
    slope = np.polyfit(at[head], g[head], 1)[0] if len(head) > 2 else 0.0
    first = np.arange(len(at)) < k[0]
    g[first] = g[k[0]] + slope * (at[first] - at[k[0]])
    g = np.interp(at, at[np.isfinite(g)], g[np.isfinite(g)])
    return [at.round(1).tolist(), np.maximum(g, 0.0).round(2).tolist()]


def plan(wps: WPS, gap: list[list[float]]) -> WPS:
    """잰 틈 → 이 구간의 실행 조건. 속도가 WPS 기준에 가장 가까운 패스 수를 고른다."""
    r, (s, g) = wps.root_gap_mm, gap
    if not (r.contains(min(g)) and r.contains(max(g))):
        raise CannotFill(f"루트 간격 {min(g):.1f}~{max(g):.1f} mm 가 {wps.wps_id} 의 허용범위 {r.lo:g}~{r.hi:g} mm 밖 — 사람이 확인해야 함")
    best = None
    for n in range(int(wps.pass_range.lo), int(wps.pass_range.hi) + 1):
        job = replace(wps, passes=n, gap_mm=gap)
        v = np.array([pass_motion(job, p, np.array(s))[0] for p in range(n)])
        heat = wps.heat_input() * wps.travel_speed_mm_s / v
        if heat.min() < wps.heat_input_kj_mm.lo or heat.max() > wps.heat_input_kj_mm.hi:
            continue
        off = abs(np.log(v / wps.travel_speed_mm_s)).max()
        if best is None or off < best[0]:
            best = off, job
    if best is None:
        raise CannotFill(f"루트 간격 {min(g):.1f}~{max(g):.1f} mm 를 허용된 패스 수와 입열량 안에서 채울 수 없음 — 사람이 확인해야 함")
    return best[1]


def replan(job: WPS, level: list[list[float]], k0: int | None = None, closed_mm: float = 0.0) -> WPS:
    """패스 k0(없으면 마지막) 를 앞두고 다시 잰 채움 높이 → 남은 만큼만 채우는 조건. closed_mm: 그사이 틈이 좁아진 양. 용착이 예상보다 적어 한 번에 못 채우면 한 패스를 더한다."""
    k0 = job.passes - 1 if k0 is None else k0
    for n in (k0 + 1, k0 + 2):
        new = replace(job, passes=n, filled_mm=[k0, *level, *([job.passes] if k0 != job.passes - 1 else [])], closed_mm=round(closed_mm, 3))
        v = np.array([pass_motion(new, p, np.array(level[0]))[0] for p in range(k0, n)])
        heat = job.heat_input() * job.travel_speed_mm_s / v
        if job.pass_range.contains(n) and heat.min() >= job.heat_input_kj_mm.lo and heat.max() <= job.heat_input_kj_mm.hi:
            return new
    raise CannotFill(f"마지막 층 앞의 높이 {min(level[1]):.1f}~{max(level[1]):.1f} mm 에서는 허용된 패스 수와 입열량으로 마무리할 수 없음 — 사람이 확인해야 함")


LAYER_MM = {"3G": 25.0, "5G": 25.0}      # 한 줄로 쌓는 층 폭의 사전 인정 한계 (AWS D1.1 의 split layer 규정으로 인용되는 값: 수직 1 in, 그 밖 5/8 in). shortcut: 규격 원문이 아니라 인용으로 정한 값, 사내 적용 규격판으로 확인한다


def summary(job: WPS) -> dict:
    """기록과 승인 문구에 쓸 값. 층 폭이 사전 인정 한계를 넘으면 실제로는 그 넓은 위빙을 PQR 로 인정받거나 층을 두 줄로 나눠야 한다 (로봇은 한 줄로 쌓는다, 행동은 바꾸지 않는다)."""
    s = np.array(job.gap_mm[0])
    v, amp = zip(*(pass_motion(job, p, s) for p in range(job.passes)))
    heat = [job.heat_input() * job.travel_speed_mm_s / x for x in v]
    width = bead_cross_section(job)[0] - 2 * job.weaving.amplitude_mm + 2 * max(float(np.max(x)) for x in amp)   # 가장 넓은 층의 폭 (위빙 없는 비드 + 양쪽 진폭)
    limit = LAYER_MM.get(job.position, 16.0)
    return {"gap_min_mm": min(job.gap_mm[1]), "gap_max_mm": max(job.gap_mm[1]), "passes": job.passes,
            "speed_mm_s": [[round(float(x.min()), 2), round(float(x.max()), 2)] for x in v],
            "weave_mm": [[round(float(np.min(x)), 2), round(float(np.max(x)), 2)] for x in amp],
            "heat_kj_mm": [round(float(min(x.min() for x in heat)), 2), round(float(max(x.max() for x in heat)), 2)],
            "layer_width_max_mm": round(width, 1), "single_layer_prequalified": bool(width <= limit)}
