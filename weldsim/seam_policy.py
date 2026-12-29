"""학습된 용접선 보정 정책(base-v1). 레이저 추적기가 잰 값을 받아 토치를 옮길 양(옆, 높이)을 낸다.

정책: github.com/seongbean/Welding-Robot 의 Release base-policy-v1 (은닉 256 두 층 MLP, 입력 57 → 출력 7).
  규칙 전문가의 시연을 행동 복제로 배웠다. 시편 네 종류(T 필릿, 코너, 맞대기 V홈, 배관 원주), OPTi3.
  그 저장소에는 라이선스가 없다 → 밖에 공개하기 전에 원작자 확인이 필요하다.
입력은 레이저가 이미 재는 값이다: 토치 뒤 10 mm ~ 앞 30 mm 아홉 자리에서 용접선이 기준선보다 (옆, 높이)로 벗어난 양.
출력 7개 중 옆·높이 보정만 쓴다. 속도와 위빙은 WPS 가 정한다.

  Guide   정책이 토치를 몬다. 로봇개에서만, 추적기 값에서 LIMIT_FROM_TRACKER_MM 안에서만 (docs/DECISIONS.md 의 예외)
  Shadow  토치는 추적기가 몰고, 정책은 같은 순간에 답만 낸다 (비교용)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .sensor import seam_frame

WEIGHTS = Path(__file__).parent.parent / "assets" / "policy" / "base-v1.npz"
OFFSETS = np.arange(-10, 31, 5)           # 정책이 보는 자리: 토치에서 용접선을 따라 [mm]
LIMIT_MM = 5.0                            # 학습 범위(수 mm)를 넘는 답은 자른다
PERIOD_S = 0.1                            # 정책은 1초에 열 번 답한다
NAMES = [f"sec_{c}_{o:+d}" for o in OFFSETS for c in ("lat", "h", "gap")] + [f"sec_valid_{o:+d}" for o in OFFSETS]
NAMES += [f"sec_{c}_{o:+d}" for o in OFFSETS for c in ("work", "travel")] + ["s", "mode_weave", "mode_straight"]


class SeamPolicy:
    def __init__(self, path=WEIGHTS):
        d = np.load(path, allow_pickle=False)
        if list(d["obs_names"]) != NAMES:
            raise ValueError("정책 입력의 순서가 이 코드와 다르다")
        self.layers = [(d[f"w{k}"], d[f"b{k}"]) for k in range(3)]
        self.mu_o, self.sd_o, self.mu_a, self.sd_a = (d[k] for k in ("mu_o", "sd_o", "mu_a", "sd_a"))
        self.sha256 = str(d["sha256"])

    def __call__(self, bins: dict[int, np.ndarray], s_mm: float, length_mm: float, weaving: bool) -> np.ndarray:
        """bins: 용접선 위치[mm] → 기준선에서 벗어난 (옆, 높이) [mm]. 반환: 더할 (옆, 높이) 보정 [mm]."""
        sec, valid = np.zeros((len(OFFSETS), 3)), np.zeros(len(OFFSETS))
        for k, o in enumerate(OFFSETS):
            at = round(s_mm + o)
            found = next((bins[at + d] for d in (0, -1, 1, -2, 2) if at + d in bins), None)
            if found is not None:
                sec[k, :2], valid[k] = found, 1.0
        x = np.concatenate([sec.ravel(), valid, np.zeros(2 * len(OFFSETS)), [s_mm / length_mm, weaving, not weaving]])
        x = (x - self.mu_o) / self.sd_o
        for w, b in self.layers[:-1]:
            x = np.maximum(w @ x + b, 0)
        w, b = self.layers[-1]
        return np.clip(((w @ x + b) * self.sd_a + self.mu_a)[:2], -LIMIT_MM, LIMIT_MM)


class Memory:
    """추적기가 잰 값을 용접선 1 mm 칸에 쌓고 정책에 묻는다. 기준선은 아크를 켜기 전에 훑어 잰 위치와 기울기."""

    def __init__(self, policy: SeamPolicy, hist: list, offset, slope, s_seen: float, length_m: float, weaving: bool):
        self.policy, self.hist, self.used = policy, hist, 0
        self.line = lambda s: offset + slope * (s - s_seen)
        self.length_mm, self.weaving = length_m * 1000, weaving
        # 토치 자리의 값이 비면 정책이 제한값(5 mm)까지 튄다 → 시작 부분(레이저가 못 본 곳)은 기준선 그대로, 도중에 못 잰 자리는 직전 값으로 채운다
        self.bins, self.top = {int(OFFSETS[0]): np.zeros(2)}, int(OFFSETS[0])

    def see(self, n: int | None = None):
        for s, off in self.hist[self.used:n]:
            at = round(s * 1000)
            self.bins |= {k: self.bins[self.top] for k in range(self.top + 1, at)} | {at: (off - self.line(s)) * 1000}
            self.top = max(self.top, at)
        self.used = len(self.hist) if n is None else n

    def ask(self, s: float) -> np.ndarray:
        """위치 s [m] 에서 기준선에 더할 (옆, 높이) [m]."""
        return self.policy(self.bins, s * 1000, self.length_mm, self.weaving) / 1000


class Guide:
    """정책이 토치를 몬다. 추적기는 계속 재고, 정책이 추적기에서 너무 벗어나면 그 순간은 추적기 값을 쓴다."""
    BASES = ("quadruped",)
    LIMIT_FROM_TRACKER_MM = 0.3

    def __init__(self, tracker, policy: SeamPolicy | None = None):
        self.tracker, self.policy = tracker, policy or SeamPolicy()

    def start(self, base_name: str, seam, wps, dt: float):
        if base_name not in self.BASES:
            raise ValueError(f"학습 정책은 {self.BASES} 에서만 토치를 몰 수 있다: {base_name}")
        t = self.tracker
        self.mem = Memory(self.policy, t.hist, t.offset, t.slope, t.s_seen, seam.length, wps.weaving.pattern != "none")
        self.every, self.i, self.back, self.dev = max(1, round(PERIOD_S / dt)), 0, 0, []

    def correct(self, pose: np.ndarray, seam, ctwd_m: float) -> np.ndarray:
        safe = self.tracker.correct(pose, seam, ctwd_m)
        s, _, _, lat = seam_frame(seam, pose[:3, 3] + pose[:3, 2] * ctwd_m)
        if self.i % self.every == 0:
            self.mem.see()
            self.fix = self.mem.ask(s)
        self.i += 1
        d = self.mem.line(s) + self.fix
        out = pose.copy()
        out[:3, 3] += d[0] * lat + d[1] * seam.normal(s)
        self.dev.append(float(np.linalg.norm(out[:3, 3] - safe[:3, 3]) * 1000))
        if self.dev[-1] > self.LIMIT_FROM_TRACKER_MM:
            self.back += 1
            return safe
        return out

    def stats(self) -> dict:
        return {"guide": "base-v1", "policy_sha256": self.policy.sha256[:16], "policy_limit_mm": self.LIMIT_FROM_TRACKER_MM,
                "policy_fallback_ratio": round(self.back / max(1, self.i), 4), "policy_dev_max_mm": round(max(self.dev, default=0.0), 3)}


class Shadow:
    """실행기에 붙여 두면 아크가 켜진 매 순간의 '정책이었다면 갔을 자리'를 남긴다. 실행기의 동작은 바꾸지 않는다."""

    def __init__(self, executor, policy: SeamPolicy | None = None):
        self.exec, self.policy = executor, policy or SeamPolicy()
        self.steps: list[tuple] = []
        tracker, correct, believed, drive = executor.tracker, executor.tracker.correct, executor.arm_base_believed, executor.drive

        def on_correct(pose, seam, ctwd_m):
            self._last = pose, correct(pose, seam, ctwd_m), len(tracker.hist), tracker.offset, tracker.slope, tracker.s_seen
            return self._last[1]

        def on_believed():
            self._bel = believed()
            return self._bel

        def on_drive(q, dt, wps, arc_pass):
            bel = self._bel                                       # 이 목표를 풀 때 로봇이 믿은 베이스 자세
            drive(q, dt, wps, arc_pass)
            if arc_pass >= 0:
                self.steps.append((*self._last, executor.arm_base_true() @ np.linalg.inv(bel)))
        tracker.correct, executor.arm_base_believed, executor.drive = on_correct, on_believed, on_drive

    def paths(self, seam, wps, dt: float) -> dict[str, np.ndarray]:
        """방금 끝난 패스의 아크 점 [m]: 추적기 / 정책 / 학습 없이 정책과 같은 창(뒤 10 ~ 앞 30 mm)에 직선 맞춤 / 시작할 때 잰 기준선만."""
        ctwd = wps.ctwd_mm / 1000.0
        mem = Memory(self.policy, self.exec.tracker.hist, *self.steps[0][3:6], seam.length, wps.weaving.pattern != "none")
        every, fix, fit = max(1, round(PERIOD_S / dt)), np.zeros(2), np.zeros(2)
        out = {"tracker": [], "policy": [], "fit": [], "line": []}
        for i, (pose, tracked, n, *_, slip) in enumerate(self.steps):
            mem.see(n)
            tip = pose[:3, 3] + pose[:3, 2] * ctwd
            s, _, _, lat = seam_frame(seam, tip)
            if i % every == 0:
                fix = mem.ask(s)
                win = [k for k in range(round(s * 1000) + OFFSETS[0], round(s * 1000) + OFFSETS[-1] + 1) if k in mem.bins]
                fit = np.polyfit(np.array(win) - s * 1000, np.array([mem.bins[k] for k in win]), 1)[1] / 1000
            up = seam.normal(s)
            for name, d in (("line", 0.0), ("fit", fit), ("policy", fix)):
                d = mem.line(s) + d
                out[name].append(slip @ [*(tip + d[0] * lat + d[1] * up), 1.0])
            out["tracker"].append(slip @ [*(tracked[:3, 3] + tracked[:3, 2] * ctwd), 1.0])
        self.steps = []
        return {k: np.array(v)[:, :3] for k, v in out.items()}
