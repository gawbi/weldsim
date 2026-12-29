"""고로 둘레의 무대 장치: 타워크레인, 조명탑, 비계, 자재. 넓은 컷 전용이고 용접·일정과는 무관하다 (순수 numpy).

치수는 모두 가상 값이다. site/plant.py 의 단지에는 넣지 않는다 → 용접선과 기록이 바뀌지 않는다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .builder import Site


@dataclass
class Flood:
    """투광등 하나."""
    at: np.ndarray
    aim: np.ndarray
    power: float = 1.0
    warm: bool = False
    cone: float = 34.0


def lattice(s: Site, a, b, half: float, bay: float, mat: str, r: float, up=(0, 0, 1)):
    """네 줄 트러스 기둥·팔."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = np.linalg.norm(b - a); d = (b - a) / L
    ref = np.asarray(up, float) if abs(np.dot(up, d)) < 0.9 else np.array([1.0, 0, 0])
    u = np.cross(ref, d); u /= np.linalg.norm(u)
    v = np.cross(d, u)
    cor = [half * (i * u + j * v) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    for c in cor:
        s.rod(a + c, b + c, 1.6 * r, mat, 0.0)
    n = max(1, round(L / bay))
    for k in range(n):
        p, q = a + d * L * k / n, a + d * L * (k + 1) / n
        for i in range(4):
            e, f = cor[i], cor[(i + 1) % 4]
            s.rod(p + e, p + f, r, mat, 0.0)
            s.rod(p + (e if k % 2 else f), q + (f if k % 2 else e), r, mat, 0.0)


def tower_crane(s: Site, at, height: float, jib: float, az_deg: float, hook: float, drop: float) -> list[np.ndarray]:
    """타워크레인. hook: 트롤리까지의 거리, drop: 훅을 내린 길이. 반환: 항공 장애등 자리."""
    p = np.array([*at, 0.0]); top = p + [0, 0, height]
    d = np.array([np.cos(np.radians(az_deg)), np.sin(np.radians(az_deg)), 0.0])
    s.box(p + [0, 0, 0.5], (6, 6, 1.0), "concrete", 0.0)
    lattice(s, p, top, 1.0, 2.4, "yellow", 0.055)
    s.box(top + [0, 0, 0.6], (2.8, 2.8, 1.2), "steel", 0.0)
    lattice(s, top + 1.5 * d + [0, 0, 2.0], top + jib * d + [0, 0, 2.0], 0.7, 1.8, "yellow", 0.04)
    lattice(s, top - 1.5 * d + [0, 0, 2.0], top - 15 * d + [0, 0, 2.0], 0.7, 1.8, "yellow", 0.04)
    R = np.column_stack([d, np.cross([0, 0, 1.0], d), [0, 0, 1.0]])
    s.box(top - 14 * d + [0, 0, 0.6], (2.6, 1.8, 3.2), "concrete", 0.0, R)
    s.box(top + 1.9 * d + 1.6 * R[:, 1] + [0, 0, 1.2], (1.7, 1.5, 2.0), "cladding", 0.0, R)
    peak = top + [0, 0, 10.0]
    for q in (top + 0.9 * d, top - 0.9 * d):
        s.rod(q + [0, 0, 1.2], peak, 0.10, "yellow", 0.0)
    for q in (top + 0.62 * jib * d, top + 0.30 * jib * d, top - 14 * d):
        s.rod(peak, q + [0, 0, 2.8], 0.035, "steel", 0.0)
    t = top + hook * d + [0, 0, 1.2]
    for e in (-0.25, 0.25):
        s.rod(t + e * d, t + e * d - [0, 0, drop], 0.022, "steel", 0.0)
    s.box(t - [0, 0, drop + 0.4], (0.7, 0.35, 0.9), "yellow", 0.0, R)
    load = t - [0, 0, drop + 3.4]                                  # 매단 철피 한 장
    for e in (-1.6, 1.6):
        s.rod(t - [0, 0, drop + 0.8], load + e * d + [0, 0, 1.2], 0.018, "steel", 0.0)
    s.panel(load[:2] - 7.0 * R[:, 1][:2], load[2] - 1.2, load[2] + 1.2, 7.0, 7.0, np.radians(az_deg + 90 - 15), np.radians(az_deg + 90 + 15), 0.05, "shell", 0.0)
    return [peak + [0, 0, 0.3], top + jib * d + [0, 0, 3.0], top - 15 * d + [0, 0, 3.0]]


def light_tower(s: Site, at, height: float, aim, power: float = 1.0, warm: bool = False) -> Flood:
    """이동식 조명탑: 발전기 수레 + 기둥 + 등 넷."""
    p = np.array([*at, 0.0]); aim = np.asarray(aim, float)
    head = p + [0, 0, height]
    f = (aim - head) / np.linalg.norm(aim - head)
    side = np.cross(f, [0, 0, 1.0]); side /= np.linalg.norm(side)
    up = np.cross(side, f)
    R = np.column_stack([side, f, up])
    s.box(p + [0, 0, 0.75], (2.4, 1.3, 1.1), "yellow", 0.0)
    s.rod(p, head, 0.07, "galva", 0.0)
    s.rod(head - 1.1 * side, head + 1.1 * side, 0.05, "galva", 0.0)
    for x in (-0.85, -0.28, 0.28, 0.85):
        s.box(head + x * side + 0.05 * f, (0.46, 0.16, 0.40), "steel", 0.0, R)
    return Flood(head + 0.35 * f, aim, power, warm)


def scaffold(s: Site, x, y, z, nx: int, ny: int, nz: int, bay=(2.0, 1.2, 2.0)):
    """비계: 세로대·가로대·가새·발판."""
    bx, by, bz = bay
    for i in range(nx + 1):
        for j in range(ny + 1):
            s.rod((x + i * bx, y + j * by, z), (x + i * bx, y + j * by, z + nz * bz + 1.0), 0.026, "galva", 0.0)
    for k in range(1, nz + 1):
        h = z + k * bz
        for j in range(ny + 1):
            for e in (0.0, 0.5, 1.0):
                s.rod((x, y + j * by, h + e), (x + nx * bx, y + j * by, h + e), 0.024, "galva", 0.0)
        for i in range(nx + 1):
            s.rod((x + i * bx, y, h), (x + i * bx, y + ny * by, h), 0.024, "galva", 0.0)
        s.box((x + nx * bx / 2, y + ny * by / 2, h + 0.04), (nx * bx, ny * by - 0.1, 0.04), "ore", 0.0)
        for i in range(k % 2, nx, 2):
            s.rod((x + i * bx, y, h - bz), (x + (i + 1) * bx, y, h), 0.022, "galva", 0.0)


def clutter(s: Site, rng, boxes):
    """자재 더미: 파이프 묶음, 철판, 컨테이너, 드럼. boxes: [(x, y, 종류)]."""
    for x, y, kind in boxes:
        if kind == "pipes":
            r, L = float(rng.uniform(0.18, 0.36)), float(rng.uniform(7, 11))
            for row in range(3):
                for i in range(5 - row):
                    cy = y + (i + row / 2) * 2 * r
                    s.rod((x - L / 2, cy, 0.15 + r + row * 1.74 * r), (x + L / 2 + rng.uniform(-.3, .3), cy, 0.15 + r + row * 1.74 * r), r, "pipe", 0.0)
        elif kind == "plates":
            a = rng.uniform(-0.2, 0.2); R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
            for k in range(7):
                s.box((x + rng.uniform(-.1, .1), y + rng.uniform(-.1, .1), 0.2 + 0.11 * k), (5.5, 2.4, 0.05), "shell", 0.0, R)
                for e in (-2, 2):
                    s.box((x + e * np.cos(a), y + e * np.sin(a), 0.145 + 0.11 * k), (0.12, 2.3, 0.06), "ore", 0.0, R)
        elif kind == "container":
            s.box((x, y, 1.3), (6.06, 2.44, 2.59), str(rng.choice(["pipe_blue", "pipe_red", "cladding"])), 0.0)
        elif kind == "barrier":
            for k in range(5):
                s.box((x + 2.1 * k, y, 0.4), (2.0, 0.35, 0.8), "concrete", 0.0)
        elif kind == "drum":
            R = 0.8
            for e in (-0.5, 0.5):
                s.rod((x, y + e, R), (x, y + e + 0.07, R), R, "ore", 0.0)
            s.rod((x, y - 0.5, R), (x, y + 0.5, R), 0.6 * R, "coal", 0.0)


def road_masts(s: Site) -> np.ndarray:
    """단지 도로를 따라 선 조명 기둥 (높이 25 m). 반환: 등 자리."""
    P = [(x, y) for x in range(660, 1900, 80) for y in (140, 330)] + [(x, y) for x in (360, 740, 1215) for y in range(-100, 340, 80)] + [(x, 141) for x in range(380, 660, 70)]
    for x, y in P:
        s.rod((x, y, 0), (x, y, 25), 0.16, "galva", 0.0)
        s.box((x, y, 25), (2.6, 2.6, 0.3), "steel", 0.0)
    return np.array([[x, y, 24.4] for x, y in P])


def night_set(seed: int = 0) -> tuple[Site, list[Flood], list[np.ndarray]]:
    """고로(550, 0) 둘레의 밤 공사장. 반환: (구조물, 투광등, 장애등 자리)."""
    s = Site(seed); rng = np.random.default_rng(seed)
    x, y = 550.0, 0.0
    red = tower_crane(s, (522, 30), 88, 58, -38, 33, 22) + tower_crane(s, (586, 44), 74, 50, 205, 26, 12)
    red += tower_crane(s, (690, 80), 66, 48, 160, 30, 20) + tower_crane(s, (470, 130), 70, 50, 20, 30, 18)
    floods = [
        light_tower(s, (527, -23), 9, (x - 3, y - 6, 26), 0.7),                     # 앞 왼쪽: 철피를 아래에서 훑는다
        light_tower(s, (571, -25), 9, (x + 4, y - 6, 29), 0.9, True),               # 앞 오른쪽, 누런빛
        light_tower(s, (529, 21), 12, (x - 6, y + 2, 34), 1.3),                     # 뒤 왼쪽: 역광
        light_tower(s, (571, 27), 12, (x + 6, y + 4, 36), 1.1, True),
        light_tower(s, (497, 46), 10, (505, 62, 18), 0.8, True),                    # 열풍로
        light_tower(s, (541, 46), 10, (539, 62, 20), 0.8),
        light_tower(s, (612, -32), 10, (600, -20, 14), 0.8, True),                  # 주상
    ]
    for at, h, aim, pw, warm in [((534, 33), 5, (541, -12, 9), 1.6, False), ((549, 36), 4, (549, -14, 10), 1.4, True),      # 구조물 뒤에서 카메라 쪽으로: 안개 속 빛살
                                 ((566, 34), 6, (558, -12, 9), 1.4, True), ((524, 14), 4.5, (535, -36, 3), 1.2, False)]:
        f = light_tower(s, at, h, aim, pw, warm); f.cone = 55.0
        floods.append(f)
    scaffold(s, x - 15, y - 19.6, 0.0, 4, 1, 4)
    scaffold(s, 573, -24.6, 0.0, 13, 1, 9)                                          # 주상 벽
    clutter(s, rng, [(524, -33, "plates"), (519, -27, "plates"), (516, -38, "pipes"), (566, -33, "pipes"), (576, -36, "container"),
                     (583, -35, "container"), (508, -20, "container"), (558, -27, "drum"), (561, -26.4, "drum"), (514, -30, "barrier"), (580, -43, "plates")])
    return s, floods, red
