"""데모 영상 가편집: 컷을 자르고 자막을 얹어 하나로 잇는다.

    python3 scripts/cut_demo.py                     # renders/demo_v8.mp4
    python3 scripts/cut_demo.py --still 8 30 55     # 그 시각의 그림만 renders/stills/ 에

컷의 속도와 그림은 바꾸지 않는다. 순서와 자막은 아래 ACTS 만 고치면 된다.
자막은 왼쪽 위에만 놓는다: 왼쪽 아래는 실행 기록 글자, 오른쪽 위는 '연출' 표기 자리다.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from weldsim.hud import FONT  # noqa: E402
from weldsim.isaac.camera import VideoWriter  # noqa: E402
from weldsim.stats import plant_totals  # noqa: E402

W, H, FPS = 1920, 1080, 30
DIP, FADE = 0.35, 0.30                  # 막이 바뀔 때 어두워지는 시간, 자막이 나타나고 사라지는 시간 [s]
TITLE = "용접할 곳으로,\n로봇이 걸어갑니다"

# 막마다 [(컷, 시작, 끝, [(나타남, 사라짐, 자막, 작은 글자, 왼쪽 자리, 위쪽 자리)])]. 시각은 컷 안의 초, 자리는 없으면 왼쪽 96·위쪽 118 화소
ACTS = [
    [("H-R1", 0.0, 6.0, []),
     ("H-S1", 0.0, 6.0, [(0.6, 5.7, TITLE, "가상 제철소 건설현장 · 시뮬레이션")])],
    [("T-S1", 5.0, 11.0, [(0.3, 2.9, "쇳물을 만드는 고로를\n짓는 현장입니다", ""), (3.1, 5.8, "단지 전체에\n용접할 이음 {seams:,}곳", "")]),
     ("S-S1", 0.0, 3.5, [(0.2, 3.4, "높고 위험한 자리에도", "")]),
     ("S-S2", 4.5, 10.0, [(0.2, 5.2, "로봇이 대신 올라갑니다", "자석발 로봇 + 용접 로봇 팔 OPTi3")])],
    [("K-S6", 0.0, 4.0, [(0.2, 3.9, "로봇개는 걷는 법을 스스로 익혔습니다", "강화학습, 가상 환경의 4,096마리")]),
     ("K-S5_hud", 0.0, 6.4, [(0.2, 3.1, "계단을 오르고", "")]),
     ("K-S9_hud", 0.5, 8.1, [(0.2, 2.3, "기둥 모서리를 돌고", ""), (2.8, 6.0, "바닥을 달려 다음 자리로 가고", "")]),
     ("K-S8_hud", 0.0, 8.8, [(0.2, 3.7, "벽을 걷습니다", "자석이 안 되는 강판에는 진공발 (제안하는 구성)", 1010), (5.2, 8.6, "벽 너머에도 한 대 더", "", 1010)])],
    [("K-S1_hud", 0.0, 6.0, [(0.2, 2.5, "도면과 현장은 늘 조금 다릅니다", ""), (2.8, 5.8, "레이저로 실제 자리를 찾아", "")]),
     ("K-S11_hud", 1.5, 5.0, [(0.2, 3.4, "벌어진 틈을 재서\n쌓을 층수를 정하고", "")]),
     ("K-S12_hud", 3.0, 8.5, [(0.2, 1.5, "쌓은 높이를 다시 재서", ""), (1.7, 5.4, "모자라면 한 층 더 쌓습니다", "")]),
     ("K-S10", 0.5, 3.0, [(0.1, 2.4, "연기는 바로\n빨아들입니다", "연기는 보기용 그림입니다", 1010)])],
    [("H-R2_hud", 1.5, 6.0, [(0.2, 4.3, "용접한 자리를 다시 살펴보고", "")]),
     ("H-R2_hud", 6.0, 10.5, [(0.2, 2.3, "잘못된 곳은 갈아낸 뒤", ""), (2.5, 4.4, "다시 용접합니다", "")]),
     ("H-R2_hud", 13.4, 19.6, [(2.7, 6.0, "고친 자리도 다시 확인합니다", "")])],
    [("C-S1", 0.6, 8.0, [(0.2, 3.4, "일을 맡기면 AI가 절차서를 찾고", "", 620, 26), (3.8, 7.2, "용접은 사람이 승인해야 시작합니다", "", 620, 26)])],
    [("T-S3", 0.5, 4.0, [(0.2, 3.4, "한 대가 아니라, 수백 대가", "")]),
     ("H-S2", 0.0, 4.0, [(0.2, 3.8, "밤에도 이어서", "")]),
     ("H-S4_hud", 1.0, 7.0, [(0.3, 5.6, "단지 하나를 함께 용접해 갑니다", "")])],
    [("T-S3", 5.0, 8.0, [(0.3, 2.9, "마지막 철판까지 이어 붙이면", "")]),
     ("E-S1", 0.3, 9.0, [(0.3, 3.0, "고로에 불이 들어가고", ""), (4.2, 7.8, "제철소가 깨어납니다", "첫 가동 · 고로에서 첫 쇳물이 나오는 순간")]),
     ("E-S2", 1.0, 9.0, [(2.5, 7.4, TITLE, "OPTi3 용접 로봇 시뮬레이션 · 실제 제철소가 아닌 가상 단지입니다")])],
]


def frames(name: str, a: float, b: float):
    """컷의 a~b 초를 한 장씩."""
    n = round((b - a) * FPS)
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", f"{a:.4f}", "-i", str(ROOT / "renders" / f"{name}.mp4"), "-frames:v", str(n),
                          "-vf", f"scale={W}:{H}:flags=lanczos", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    size = W * H * 3
    for i in range(n):
        buf = p.stdout.read(size)
        if len(buf) < size:
            raise RuntimeError(f"{name}: {a}~{b}초를 달라고 했는데 {i}장({i / FPS:.1f}초)밖에 없다")
        yield np.frombuffer(buf, np.uint8).reshape(H, W, 3)
    p.stdout.close()
    p.wait()


@lru_cache
def caption(text: str, small: str, x: int = 96, y: int = 118) -> tuple[np.ndarray, np.ndarray]:
    """(글자 그림, 가림 정도 0~1). 밝은 배경에서도 읽히게 글자 둘레를 어둡게 한다."""
    big = 88 if "\n" in text else 64
    F = ImageFont.truetype(FONT.format("B"), big)
    f = ImageFont.truetype(FONT.format("B"), 34)
    im = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(im)
    for line in text.split("\n"):
        assert x + d.textlength(line, F) < W - 96, f"자막이 화면을 넘는다: {line}"
        d.text((x, y), line, 255, F)
        y += big * 1.28
    if small:
        d.text((x + 3, y + 12), small, 240, f)
    glyph = np.asarray(im, np.float32) / 255
    dark = np.asarray(im.filter(ImageFilter.GaussianBlur(34)), np.float32) / 255
    edge = np.asarray(im.filter(ImageFilter.GaussianBlur(5)), np.float32) / 255
    return glyph[..., None], np.clip(2.4 * dark + 1.1 * edge, 0, 0.78)[..., None]


def shade(t: float, a: float, b: float, w: float) -> float:
    return float(np.clip(min((t - a) / w, (b - t) / w), 0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "renders" / "demo_v8.mp4"))
    ap.add_argument("--still", type=float, nargs="*")
    a = ap.parse_args()
    values = {"seams": plant_totals()["seams_total"]}                 # 자막의 수치도 기록에서 읽는다
    video, now = None if a.still else VideoWriter(a.out, (W, H), FPS), 0.0
    want = {round(s * FPS) for s in a.still or []}
    for act in ACTS:
        long, at = sum(e - s for _, s, e, _ in act), 0.0
        for name, s, e, words in act:
            print(f"{now + at:6.1f}초  {name:9s} {s:.1f}~{e:.1f}  {' / '.join(w[2] for w in words)}".replace("\n", " ").format(**values), flush=True)
            if want and not any(round((now + at) * FPS) <= k < round((now + at + e - s) * FPS) for k in want):
                at += e - s
                continue
            for i, img in enumerate(frames(name, s, e)):
                t, k = i / FPS, round((now + at) * FPS) + i
                if want and k not in want:
                    continue
                out = img.astype(np.float32)
                for on, off, text, *rest in words:
                    v = shade(t, on, off, FADE)
                    if v > 0:
                        glyph, dark = caption(text.format(**values), *rest)
                        out = out * (1 - v * dark)
                        out += (250 - out) * glyph * v
                out *= shade(at + t, -1 / FPS, long, DIP)
                out = out.clip(0, 255).astype(np.uint8)
                if video:
                    video.add(out)
                else:
                    Image.fromarray(out).save(ROOT / "renders" / "stills" / f"demo_v8_{k / FPS:06.1f}.png")
            at += e - s
        now += long
    if video:
        video.close()
    print(f"합계 {now:.1f}초")


if __name__ == "__main__":
    main()
