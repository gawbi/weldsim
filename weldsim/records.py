"""6단계: 용접 이력 기록 (JSON Lines)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np


def _jsonable(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, float) and (v == float("inf")):
        return "inf"
    return v


class WeldRecord:
    def __init__(self, path: str | Path | None = None):
        self.events: list[dict] = []
        self.path = Path(path) if path else None
        self.clock = None                      # 시뮬 시각을 주는 함수. 있으면 sim_t 를 같이 남긴다 (영상·테이크와 맞추는 기준)

    def log(self, step: str, **kw) -> None:
        sim = {} if self.clock is None else {"sim_t": round(float(self.clock()), 4)}
        ev = {"t": time.time(), **sim, "step": step, **{k: _jsonable(v) for k, v in kw.items()}}
        self.events.append(ev)
        if self.path:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(ev, ensure_ascii=False, default=_jsonable) + "\n")

    def summary(self) -> dict:
        out = {}
        for e in self.events:
            out[e["step"]] = out.get(e["step"], 0) + 1
        return out
