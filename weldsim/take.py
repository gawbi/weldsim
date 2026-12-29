"""테이크: 한 번 실행한 로봇 동작의 프레임별 기록 (npz).

실행기의 on_frame 에 add 를 걸어 저장하고, isaac/shots.py 가 같은 동작을 다시 그린다.
물리를 다시 풀지 않으므로 조명·카메라를 바꿔 여러 번 렌더할 수 있다.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .executor import GRIND
from .seam import Seam
from .wps import WPS


class Take:
    FIELDS = ("t", "q", "base", "arc", "arc_pass")       # 실행기 on_frame 의 인자 순서와 같다

    LASER_PTS = 96

    def __init__(self, tracker=None, legs=None, grinder=None):
        """tracker 를 주면 그때그때의 레이저 단면 점도, legs·grinder 를 주면 그 함수가 돌려주는 다리 관절각과 그라인더 위치(0 올림 ~ 1 내림)도 같이 남긴다."""
        self._grinder, self._grinder_rows = grinder, []
        self._rows: list[tuple] = []
        self._legs, self._leg_rows = legs, []
        self._tracker, self._laser = tracker, []

    def add(self, t, q, base, arc, arc_pass):
        prof = None if self._tracker is None else self._tracker.last_profile
        if prof is not None and len(prof):
            self._laser.append(prof[np.linspace(0, len(prof) - 1, self.LASER_PTS).astype(int)].astype(np.float32))
        elif self._tracker is not None:
            self._laser.append(np.full((self.LASER_PTS, 3), np.nan, np.float32))
        if self._legs is not None:
            self._leg_rows.append(np.array(self._legs(), np.float32))
        if self._grinder is not None:
            self._grinder_rows.append(float(self._grinder()))
        self._rows.append((float(t), np.array(q, float), np.array(base, float), np.array(arc, float), int(arc_pass)))

    def save(self, path: str | Path, wps: WPS, seam: Seam, **meta) -> None:
        """meta 에는 어떤 실행인지(베이스, 기록 파일 등)를 남긴다."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, **{k: np.array([r[i] for r in self._rows]) for i, k in enumerate(self.FIELDS)},
            laser=np.array(self._laser, np.float32), legs=np.array(self._leg_rows, np.float32),
            grinder=np.array(self._grinder_rows, np.float32), seam_points=seam.points, seam_up=seam.surface_normal,
            seam_normal=seam.normals if seam.normals is not None else seam.surface_normal,
            wps=json.dumps(wps.to_dict(), ensure_ascii=False), meta=json.dumps(meta, ensure_ascii=False))


def load_take(path: str | Path) -> dict:
    """필드 배열 + laser(N,96,3 또는 빈 배열), legs(다리 관절각 또는 빈 배열), wps(WPS), seam(실제 용접선), meta(dict)."""
    with np.load(path) as d:
        return {**{k: d[k] for k in Take.FIELDS}, "laser": d["laser"], "legs": d["legs"] if "legs" in d else np.zeros(0),
                "grinder": d["grinder"] if "grinder" in d and len(d["grinder"]) else (d["arc_pass"] == GRIND).astype(float),     # 남기지 않은 옛 테이크
                "wps": WPS.from_dict(json.loads(str(d["wps"]))),
                "seam": Seam(d["seam_points"], d["seam_up"] if "seam_up" in d else None, d["seam_normal"]) if d["seam_normal"].ndim == 2 else Seam(d["seam_points"], d["seam_normal"]),
                "meta": json.loads(str(d["meta"]))}
