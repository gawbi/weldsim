"""용접부 냉각 근사와 발광색. 시뮬레이터는 열을 풀지 않는다 — 화면 색을 정하는 데만 쓴다.

후판 이동 점열원(Rosenthal) 식의 중심선 온도: T - T0 = 입열량 / (2π·λ·경과시간).
입열량은 WPS 값이므로, 전류를 올리거나 속도를 낮추면 식는 구간이 실제로 길어진다.
"""

from __future__ import annotations

import numpy as np

MELT_K = 1790.0               # 탄소강 액상선 부근
CONDUCTIVITY = 35.0           # 고온 탄소강 열전도도 [W/mK], 문헌 범위 30~40


def weld_temperature(age_s, heat_input_kj_mm: float, t0_c: float = 20.0) -> np.ndarray:
    """아크가 지나간 뒤 age_s 초의 비드 온도 [K] (용융 온도에서 잘라 냄)."""
    t0 = t0_c + 273.15
    q = heat_input_kj_mm * 1e6                                         # J/m
    return np.minimum(MELT_K, t0 + q / (2 * np.pi * CONDUCTIVITY * np.maximum(age_s, 1e-3)))


def glow_rgb(temp_k) -> np.ndarray:
    """흑체 발광색 (용융 온도의 빨강 = 1). 약 800 K 아래는 사실상 0.

    색(채널 비율)은 빈 근사 그대로 쓴다. 밝기 차이는 만 배가 넘어 화면에 못 담으므로
    빨강 기준 밝기만 지수 0.35 로 눌러 카메라 노출을 흉내 낸다.
    """
    lam = np.array([0.61, 0.55, 0.465])                                # µm (R, G, B)
    T = np.maximum(np.atleast_1d(np.asarray(temp_k, float)), 300.0)[:, None]
    chroma = np.exp(-14388.0 * (1 / lam - 1 / lam[0]) / T) * (lam[0] / lam) ** 5
    return np.exp(-14388.0 / lam[0] * (1.0 / T - 1.0 / MELT_K)) ** 0.35 * chroma
