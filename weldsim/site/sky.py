"""하늘과 땅 그림을 계산해서 만든다 (사진·외부 소재 없음 → 라이선스 걱정이 없다).

hdr 파일은 Radiance RGBE, 위도·경도 배치. 해가 있는 쪽 = +X 방위.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

# 이름 → (천정 색, 지평선 색, 해 둘레 빛, 구름 색, 구름 양). 값은 상대 밝기
SKIES = {
    "day": ((0.10, 0.22, 0.52), (0.62, 0.72, 0.82), (1.0, 0.90, 0.72), (0.95, 0.95, 0.96), 0.50),
    "dusk": ((0.045, 0.075, 0.19), (0.95, 0.42, 0.16), (2.6, 1.0, 0.30), (0.75, 0.30, 0.20), 0.55),
    "dawn": ((0.07, 0.11, 0.24), (0.88, 0.50, 0.34), (2.2, 1.15, 0.55), (0.80, 0.48, 0.42), 0.50),
    "overcast": ((0.0030, 0.0042, 0.0075), (0.022, 0.024, 0.030), (0.0, 0.0, 0.0), (0.0130, 0.0145, 0.0190), 0.85),      # 구름 낀 밤, 지평선에 도시 빛
    "night": ((0.0035, 0.005, 0.012), (0.012, 0.016, 0.028), (0.0, 0.0, 0.0), (0.010, 0.011, 0.015), 0.45),
}


def fbm(shape, rng, octaves: int = 6, base=(2, 4)) -> np.ndarray:
    """가로로 이어지는 구름·얼룩 무늬 (0 근처, 표준편차 1)."""
    from scipy.ndimage import map_coordinates
    out = np.zeros(shape)
    y, x = np.meshgrid(np.arange(shape[0]) / shape[0], np.arange(shape[1]) / shape[1], indexing="ij")
    for k in range(octaves):
        n = (base[0] << k, base[1] << k)
        g = rng.normal(size=n)
        out += map_coordinates(g, [y * n[0], x * n[1]], order=3, mode="grid-wrap") * 0.55 ** k
    return (out - out.mean()) / out.std()


def sky_image(name: str, width: int = 2048, seed: int = 3) -> np.ndarray:
    """(H, W, 3) 선형 밝기. 첫 줄 = 천정."""
    zen, hor, glow, cloud, amount = (np.asarray(v, float) for v in SKIES[name])
    H = width // 2
    el = np.pi / 2 - (np.arange(H) + 0.5) / H * np.pi               # 고도각
    az = (np.arange(width) + 0.5) / width * 2 * np.pi - np.pi       # 0 = 해 쪽 (그림 한가운데)
    e, a = np.meshgrid(el, az, indexing="ij")
    t = np.clip(np.sin(np.maximum(e, 0)), 0, 1)[..., None] ** 0.45
    near = np.exp(-(1 - np.cos(a)) * 1.6)[..., None]                # 해 쪽 지평선이 더 밝다
    img = zen * t + hor * (1 - t) * (0.35 + 0.65 * near)
    cos_sun = np.cos(e) * np.cos(a) * np.cos(0.06) + np.sin(e) * np.sin(0.06)
    img = img + glow * (0.35 * np.exp((cos_sun - 1) * 18) + 0.9 * np.exp((cos_sun - 1) * 260))[..., None]
    n = fbm((H, width), np.random.default_rng(seed), base=(6, 5))
    thin = np.clip((n - (1.1 - 1.6 * amount)) / 1.4, 0, 1)
    thin = thin * np.clip(np.sin(np.maximum(e, 0)) * 5, 0, 1)       # 지평선에서는 안개에 묻힌다
    img = img * (1 - 0.75 * thin[..., None]) + cloud * (0.35 + 0.65 * near) * 0.75 * thin[..., None]
    if name == "night":                                            # 별
        rng = np.random.default_rng(seed)
        k = rng.integers(0, H // 2, 1400), rng.integers(0, width, 1400)
        img[k] += (rng.gamma(0.5, 0.16, 1400) * (1 - thin[k]))[:, None] * [0.9, 0.95, 1.0]
    ground = (e < 0)[..., None]
    return np.where(ground, hor * 0.22 * (0.35 + 0.65 * near), img).astype(np.float32)


def write_hdr(path: str | Path, img: np.ndarray):
    """Radiance RGBE (압축 없음)."""
    H, W, _ = img.shape
    m = img.max(axis=2)
    f, ex = np.frexp(m)
    k = np.where(m > 1e-32, f * 256.0 / np.maximum(m, 1e-32), 0.0)
    out = np.dstack([np.clip(img * k[..., None], 0, 255), np.where(m > 1e-32, ex + 128, 0)]).astype(np.uint8)
    with open(path, "wb") as fh:
        fh.write(f"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {H} +X {W}\n".encode())
        fh.write(out.tobytes())


LAND_RGB = np.array([0.150, 0.132, 0.112])                         # 먼 땅의 평균색 (선형)


def dirt_image(width: int = 2048, seed: int = 5) -> np.ndarray:
    """공사장 흙바닥 한 장 (이어 붙일 수 있음, sRGB 0~255)."""
    rng = np.random.default_rng(seed)
    big, mid, fine = (fbm((width, width), rng, o, (b, b)) for o, b in ((5, 3), (4, 24), (2, 400)))
    v = 1 + 0.13 * big + 0.10 * mid + 0.10 * fine
    wet = np.clip(big * 0.5 + mid * 0.35 - 0.9, 0, 1)[..., None]     # 젖은 자리는 어둡다
    c = v[..., None] * (1 - 0.5 * wet)
    c = c * LAND_RGB / c.mean()                                      # 덧댄 자리가 둘레 땅과 이어지게
    return (np.clip(c, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)




def land_image(width: int = 4096, seed: int = 8) -> np.ndarray:
    """단지 전체를 덮는 땅 한 장 (반복 없음, sRGB 0~255). 가장자리는 먼 땅 색으로 녹아든다."""
    rng = np.random.default_rng(seed)
    big, mid, fine = (fbm((width, width), rng, o, (b, b)) for o, b in ((5, 5), (5, 40), (2, 900)))
    track = fbm((width, width), rng, 3, (8, 160)) + fbm((width, width), rng, 3, (160, 8))         # 차가 다닌 자국
    v = 1 + 0.13 * big + 0.10 * mid + 0.09 * fine + 0.05 * track
    green = np.clip(big * 0.55 + 0.35 * mid - 0.75, 0, 1)[..., None] * 0.6                          # 풀이 남은 자리
    c = LAND_RGB * (1 - green) * v[..., None] + np.array([0.075, 0.092, 0.048]) * green * v[..., None]
    r = np.hypot(*np.meshgrid(*[np.linspace(-1, 1, width)] * 2))
    k = np.clip((r - 0.72) / 0.26, 0, 1)[..., None]
    c = c * (1 - k) + LAND_RGB * k
    return (np.clip(c, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)


@lru_cache(maxsize=4)
def _sky(name: str):
    img = sky_image(name)
    return img, float(img[: len(img) // 2].mean())


def mix(folder: str | Path, weights: dict[str, float], steps: int = 12) -> tuple[str, float]:
    """하늘들을 세기 weights 로 섞은 그림 하나와 그 세기. 렌더러가 돔 조명을 하나만 쓰기 때문에 필요하다.

    색 배합은 휘도 기준 steps 단계로 끊고(그림을 다시 쓰려고), 전체 밝기는 세기로 정확히 맞춘다.
    """
    lum = {n: w * _sky(n)[1] for n, w in weights.items() if w > 0}
    total = sum(lum.values())
    if total <= 0:
        return files(folder)["night"], 0.0
    k = {n: round(v / total * steps) for n, v in lum.items()}
    k = {n: c for n, c in sorted(k.items()) if c}
    if len(k) == 1:
        n = next(iter(k))
        return files(folder)[n], total / _sky(n)[1]
    p = Path(folder) / "mix" / ("_".join(f"{n}{c}" for n, c in k.items()) + ".hdr")
    img = sum(c / _sky(n)[1] * _sky(n)[0] for n, c in k.items()) / sum(k.values())       # 위쪽 반구 평균 휘도 = 1
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        write_hdr(p, img)
    return str(p), total


def files(folder: str | Path) -> dict[str, str]:
    """없으면 만들어 둔다. 반환: 이름 → 경로."""
    from PIL import Image
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    for n in SKIES:
        p = folder / f"sky_{n}.hdr"
        if not p.exists():
            write_hdr(p, sky_image(n))
        out[n] = str(p)
    for n, make in (("dirt", dirt_image), ("land", land_image)):
        p = folder / f"{n}.png"
        if not p.exists():
            Image.fromarray(make()).save(p)
        out[n] = str(p)
    return out
