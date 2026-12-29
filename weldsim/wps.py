"""1단계: WPS(용접 절차서) 파라미터 정의와 검증.

시뮬레이션에서 WPS는 '용접 조건 + 허용 범위'를 담는 설정 파일이다.
PQR 단계에서는 이 범위 안의 조합을 여러 개 돌려 합격 조건을 찾는다.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path


@dataclass
class Range:
    lo: float
    hi: float

    def contains(self, v: float) -> bool:
        return self.lo <= v <= self.hi


@dataclass
class WeavingSpec:
    pattern: str = "none"          # none | zigzag | triangle | circle
    amplitude_mm: float = 0.0      # 용접선 기준 좌우 진폭
    frequency_hz: float = 0.0      # 초당 위빙 횟수
    dwell_s: float = 0.0           # 양 끝 정지 시간 (zigzag 에서만 사용)
    amplitude_max_mm: float = 0.0  # 홈이 넓은 층에서 넓혀도 되는 진폭 (0 = 넓히지 않음)


@dataclass
class WPS:
    wps_id: str
    process: str                    # 예: "GMAW", "FCAW"
    base_metal: str                 # 예: "SM490", "9%Ni"
    thickness_mm: float
    joint: str                      # 예: "butt_V60", "fillet"
    position: str                   # 1G/2G/3G/4G, 1F/2F/...
    wire_diameter_mm: float
    current_a: float
    voltage_v: float
    travel_speed_mm_s: float
    wire_feed_mm_s: float
    work_angle_deg: float = 45.0    # 토치 작업각 (판재 면 기준)
    travel_angle_deg: float = 10.0  # 진행각 (+: push, -: drag)
    ctwd_mm: float = 15.0           # 팁-모재 거리
    preheat_c: float = 20.0
    interpass_max_c: float = 250.0
    arc_efficiency: float = 0.8     # GMAW 대략값
    weaving: WeavingSpec = field(default_factory=WeavingSpec)
    # 허용 범위 (검사/PQR 판정용)
    heat_input_kj_mm: Range = field(default_factory=lambda: Range(0.5, 2.5))
    path_tol_mm: float = 1.0        # 토치 경로 허용 오차
    passes: int = 1                 # 다층 용접 패스 수 (도면 틈 기준. 틈을 재면 fill.plan 이 다시 정한다)
    pass_range: Range | None = None      # 틈에 따라 바꿔도 되는 패스 수
    root_gap_mm: Range | None = None     # 용접해도 되는 루트 간격. None 이면 틈을 재지 않고 passes 그대로 용접한다
    gap_mm: list | None = None      # 실행할 때 채운다: 잰 루트 간격 [[용접선 위치 mm...], [틈 mm...]]
    filled_mm: list | None = None   # 실행할 때 채운다: 중간에 다시 잰 채움 높이 [패스 번호, [용접선 위치 mm...], [그 패스를 시작하기 전 높이 mm...], (마지막 층보다 앞당겨 쟀으면) 처음 계획한 패스 수]

    bevel_deg: float | None = None  # 실행할 때 채운다: 처음 훑어 잰 개선각이 도면과 다르면 그 값 (groove_of 가 joint 의 각 대신 쓴다)
    closed_mm: float = 0.0          # 실행할 때 채운다: 다시 쟀을 때까지 틈이 좁아진 양. 다시 잰 뒤의 패스들은 이만큼 좁은 홈으로 계산한다

    # ---- 계산값 ----
    def heat_input(self) -> float:
        """입열량 [kJ/mm] = η·V·I / (1000·v)."""
        return self.arc_efficiency * self.voltage_v * self.current_a / (1000.0 * self.travel_speed_mm_s)

    def deposition_area_mm2(self) -> float:
        """비드 단면적 ≈ 와이어 단면적 × 송급속도 / 진행속도 (스패터 손실 무시)."""
        wire_area = 3.141592653589793 * (self.wire_diameter_mm ** 2) / 4.0
        return wire_area * self.wire_feed_mm_s / self.travel_speed_mm_s

    def validate(self) -> list[str]:
        errs = []
        for name in ("thickness_mm", "wire_diameter_mm", "current_a", "voltage_v",
                     "travel_speed_mm_s", "wire_feed_mm_s"):
            if getattr(self, name) <= 0:
                errs.append(f"{name} 는 0보다 커야 함")
        if not 0 < self.arc_efficiency <= 1:
            errs.append("arc_efficiency 는 (0, 1] 범위")
        if self.weaving.pattern not in ("none", "zigzag", "triangle", "circle"):
            errs.append(f"알 수 없는 위빙 패턴: {self.weaving.pattern}")
        if self.weaving.pattern != "none" and self.weaving.frequency_hz <= 0:
            errs.append("위빙을 쓰면 frequency_hz > 0 이어야 함")
        if self.travel_speed_mm_s > 0 and not self.heat_input_kj_mm.contains(self.heat_input()):
            errs.append(
                f"입열량 {self.heat_input():.2f} kJ/mm 가 허용범위 "
                f"[{self.heat_input_kj_mm.lo}, {self.heat_input_kj_mm.hi}] 밖")
        if self.passes < 1:
            errs.append("passes >= 1")
        if self.pass_range and not self.pass_range.contains(self.passes):
            errs.append(f"패스 수 {self.passes} 가 허용범위 [{self.pass_range.lo:g}, {self.pass_range.hi:g}] 밖")
        if (self.root_gap_mm is None) != (self.pass_range is None):
            errs.append("root_gap_mm 과 pass_range 는 같이 적어야 함")
        return errs

    # ---- 입출력 ----
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "WPS":
        d = dict(d)
        if "weaving" in d and isinstance(d["weaving"], dict):
            d["weaving"] = WeavingSpec(**d["weaving"])
        for k in ("heat_input_kj_mm", "pass_range", "root_gap_mm"):
            if isinstance(d.get(k), dict):
                d[k] = Range(**d[k])
        return cls(**d)


def load_wps(path: str | Path) -> WPS:
    return WPS.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def find_wps(folder: str | Path, base_metal: str, position: str) -> WPS | None:
    """재질과 자세가 맞는 WPS. 없으면 None (다른 재질 것으로 대신하지 않는다)."""
    return next((w for p in sorted(Path(folder).glob("*.json")) if ((w := load_wps(p)).base_metal, w.position) == (base_metal, position)), None)


def save_wps(wps: WPS, path: str | Path) -> None:
    Path(path).write_text(json.dumps(wps.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
