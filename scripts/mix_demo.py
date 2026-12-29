"""데모 영상에 소리를 입힌다: renders/demo_v8.mp4 + renders/sound/*.mp3 → renders/demo_v9.mp4 (그림은 다시 압축하지 않는다).

    python3 scripts/mix_demo.py                 # 몇 초면 끝난다
    python3 scripts/mix_demo.py --table         # 컷마다의 크기만 보고, 영상은 만들지 않는다

컷의 시작 시각은 cut_demo.ACTS 에서 계산하므로, 컷을 넣고 빼면 cut_demo.py 를 돌린 뒤 이것만 다시 돌린다.
용접음과 그라인더 소리는 실행 기록에서 아크·그라인더가 켜져 있던 프레임에만 난다 (renders/<컷>.hud.jsonl 의 sim_t → 테이크의 arc_pass).
소리 파일은 저장소에 넣지 않는다 (음악: Higgsfield 생성, 효과음: Epidemic Sound. 새 판을 낼 때마다 효과음은 다시 내려받아야 한다).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from cut_demo import ACTS, FPS  # noqa: E402
from weldsim.executor import GRIND  # noqa: E402

SR = 48000
HIT, BAR = 103.7, 2.4                   # 음악 파일에서 절정이 터지는 시각, 한 마디 (100 BPM) [s]
CLIPS, _t = [], 0.0                     # (컷, 컷 안의 시작, 끝, 영상에서의 시작) [s]
for _act in ACTS:
    for _name, _s, _e, _ in _act:
        CLIPS.append((_name, _s, _e, _t))
        _t += _e - _s
LENGTH = _t


def at(name: str, t: float, nth: int = 0) -> float:
    """컷 안의 시각 t 가 영상에서 몇 초인지."""
    return next(v + t - s for k, (_, s, _, v) in enumerate(c for c in CLIPS if c[0] == name) if k == nth)


def load(name: str) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(ROOT / "renders" / "sound" / f"{name}.mp3"), "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"],
                         capture_output=True, check=True).stdout
    x = np.frombuffer(raw, np.float32).reshape(-1, 2).astype(float)
    return x


def level(x: np.ndarray, db: float) -> np.ndarray:
    """소리가 나는 부분의 평균 크기를 db 로."""
    p = np.mean(x ** 2, axis=1)
    return x * 10 ** (db / 20) / np.sqrt(p[p > p.max() * 1e-5].mean())


def squash(x: np.ndarray, drive_db: float) -> np.ndarray:
    """튀는 소리만 크고 나머지가 작은 녹음을 고르게 (용접음)."""
    return np.tanh(x * 10 ** (drive_db / 20))


def fade(n: int, a: float, b: float) -> np.ndarray:
    t = np.arange(n) / SR
    return np.clip(np.minimum(t / max(a, 1e-3), (n / SR - t) / max(b, 1e-3)), 0, 1)[:, None]


def put(mix: np.ndarray, x: np.ndarray, t0: float, t1: float, a: float = 0.3, b: float = 0.5, src: float = 0.0):
    """x 를 영상의 t0~t1 초에. 모자라면 되풀이하고, a·b 초에 걸쳐 나타나고 사라진다."""
    i, n = round(max(t0, 0) * SR), round((min(t1, LENGTH) - max(t0, 0)) * SR)
    n = min(n, len(mix) - i)
    mix[i:i + n] += np.take(x, np.arange(n) + round(src * SR), axis=0, mode="wrap") * fade(n, a, b)


def running(clip: str) -> list[np.ndarray]:
    """[아크, 그라인더] 가 켜진 프레임 (컷 안의 프레임 번호 순)."""
    rows = [json.loads(x) for x in (ROOT / "renders" / f"{clip.removesuffix('_hud')}.hud.jsonl").read_text().splitlines()]
    if len(rows) == 1:                                                     # 글자 없이 찍은 컷: 처음부터 끝까지 용접 중인 구간만 찍었다 (shots.K_S2, cut_fume.py)
        return [np.ones(1, bool), np.zeros(1, bool)]
    take = np.load(ROOT / rows[0]["take"], allow_pickle=True)
    k = take["arc_pass"][np.searchsorted(take["t"], [r["sim_t"] for r in rows[1:]], side="right") - 1]
    return [k >= 0, k == GRIND]


def gate(on: np.ndarray, s: float, e: float) -> np.ndarray:
    """프레임별 켜짐 → 표본별 크기 (10 ms 에 걸쳐 여닫는다)."""
    f = np.clip((np.arange(round((e - s) * SR)) / SR + s) * FPS, 0, len(on) - 1).astype(int)
    w = round(0.01 * SR)
    return np.convolve(on[f].astype(float), np.ones(w) / w, "same")[:, None]


def main():
    n = round(LENGTH * SR)
    fx, music = np.zeros((n, 2)), np.zeros((n, 2))
    arc, grinder = level(squash(load("arc"), 20), -22), level(load("grinder"), -21)

    # --- 음악: 세 토막. 출선구가 열리는 순간에 음악이 터지고, 끝이 영상 끝에 온다
    song, beat, t_open = np.vstack([level(load("music"), -19), np.zeros((10 * SR, 2))]), 0.04, at("E-S1", 3.6)
    quiet = t_open - 2.7                                                  # 터지기 전 조용한 곳에서 건너뛴다
    extra, jump = BAR * max(0, np.ceil((quiet - (HIT - 4.7)) / BAR)), 26 * BAR      # 영상이 음악보다 길면 62초에서 몇 마디 되돌아가 한 번 더 듣는다
    for t0, t1, src in ((0.0, jump, 0.0), (jump, quiet, jump - extra), (quiet, t_open + 2 * BAR, HIT - 2.7), (t_open + 2 * BAR, t_open + 4 * BAR, HIT), (t_open + 4 * BAR, LENGTH, HIT + 2 * BAR)):
        put(music, song, t0 - beat, t1 + beat, 0.0 if t0 == 0 else 2 * beat, 2 * beat if t1 < LENGTH else 1.5, src - (beat if t0 else 0))

    t = np.arange(n)[:, None] / SR
    music *= 10 ** (np.interp(t, [0, at("S-S1", 0) - 1, at("S-S1", 0) + 1], [5, 5, 0]) / 20)          # 조용한 첫머리를 조금 키운다

    # --- 바람: 바깥 장면
    wind = load("wind")
    F = np.fft.rfft(wind, axis=0)
    F[np.fft.rfftfreq(len(wind), 1 / SR) < 60] = 0                        # 작은 스피커에서 떨기만 하는 아주 낮은 소리
    wind = level(np.fft.irfft(F, len(wind), axis=0), -30)
    put(fx, wind, at("H-S1", 0) - 0.5, at("T-S1", 5) + 0.5, 1.5, 1.0)
    put(fx, wind * 1.5, at("S-S1", 0) - 0.3, at("K-S6", 0) + 0.3, 0.8, 0.8, src=30)
    put(fx, wind, at("T-S3", 5, 1), at("E-S1", 0.3) + 0.3, 0.5, 0.5, src=50)
    put(fx, wind * 1.2, at("E-S2", 1) - 0.5, LENGTH, 1.5, 2.5, src=70)

    # --- 아크·그라인더: 기록에서 켜져 있던 프레임에만
    for name, s, e, v in CLIPS:
        if not (ROOT / "renders" / f"{name.removesuffix('_hud')}.hud.jsonl").is_file():
            continue
        for x, on in zip((arc, grinder), running(name)):
            m = round((e - s) * SR)
            i = round(v * SR)
            m = min(m, n - i)
            fx[i:i + m] += np.take(x, np.arange(m) + i, axis=0, mode="wrap") * gate(on, s, e)[:m]
    put(fx, arc * 0.35, at("S-S2", 4.5), at("S-S2", 10.0), 4.0, 0.5, src=3)                    # 올라갈수록 커지는 아크 소리
    for c, nth in (("T-S3", 0), ("H-S2", 0), ("H-S4_hud", 0)):                                 # 먼 곳의 수많은 아크
        s, e, v = [(s, e, v) for nm, s, e, v in CLIPS if nm == c][nth]
        put(fx, arc * 0.6, v, v + e - s, 0.5, 0.5, src=v % 10)

    # --- 강판이 내려앉는 소리
    hit = level(load("impact"), -26)
    for t in (at("T-S1", 5.3), at("T-S1", 7.8), at("T-S1", 10.2), at("T-S3", 5.4, 1)):
        put(fx, hit, t, t + 4.0, 0.0, 1.5)

    # --- 걷는 소리, 진공 패드, 레이저
    steps = level(load("steps"), -24)
    put(fx, steps, at("K-S6", 0), at("K-S6", 4), 0.1, 0.5, src=0)
    put(fx, steps * 1.2, at("K-S5_hud", 0), at("K-S5_hud", 3.2), 0.1, 0.2, src=2.1)
    vac = level(load("vacuum"), -24)
    put(fx, vac, at("K-S8_hud", 0), at("K-S8_hud", 3.8), 0.1, 0.3, src=0.1)
    for clip, s, e in (("K-S1_hud", 0.3, 5.8), ("K-S11_hud", 1.5, 3.0), ("K-S12_hud", 3.0, 4.5)):      # 아크를 끄고 레이저로 훑는 동안
        put(fx, level(load("scan"), -26), at(clip, s), at(clip, e), 0.3, 0.6)

    # --- 출선구: 낮은 울림이 커지다가, 열리는 순간 쇳물 소리가 터진다
    lava = level(load("molten"), -19)
    i, m = round(at("E-S1", 0.3) * SR), round((t_open - at("E-S1", 0.3)) * SR)
    fx[i:i + m] += lava[:m] * (np.linspace(0, 1, m)[:, None] ** 1.5) * 0.7
    put(fx, lava * 1.3, t_open, at("E-S2", 1) + 0.8, 0.05, 1.2, src=m / SR)
    put(fx, hit * 1.6, t_open - 0.05, t_open + 4, 0.0, 1.5)

    if "--table" in sys.argv:                                              # 컷마다 음악과 효과음의 크기
        for name, s, e, v in CLIPS:
            i, j = round(v * SR), round((v + e - s) * SR)
            print(f"{v:6.1f}초 {name:9s}", *(f"{k} {10 * np.log10(np.mean(x[i:j] ** 2) + 1e-9):6.1f} dB" for k, x in (("음악", music), ("효과음", fx))))
        return
    out = np.tanh((music + fx) * 1.1)
    print(f"음악 {20 * np.log10(np.sqrt(np.mean(music ** 2))):.1f} dB, 효과음 {20 * np.log10(np.sqrt(np.mean(fx ** 2))):.1f} dB, 가장 큰 값 {np.abs(out).max():.2f}, {LENGTH:.1f}초")
    dst = ROOT / "renders" / "demo_v9.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(ROOT / "renders" / "demo_v8.mp4"), "-f", "f32le", "-ac", "2", "-ar", str(SR), "-i", "-",
                    "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-af", "volume=-1.5dB,lowpass=f=15000,alimiter=limit=0.5:level=0", "-ar", str(SR), "-c:a", "aac", "-b:a", "256k",
                    "-movflags", "+faststart", str(dst)], input=out.astype(np.float32).tobytes(), check=True)
    print("저장:", dst)


if __name__ == "__main__":
    main()
