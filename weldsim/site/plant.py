"""구조물 생성 함수와 단지 조립. 좌표·치수는 docs/STORYBOARD.md 1장의 가상 배치를 따른다 [m, Z-up]."""

from __future__ import annotations

import numpy as np

from ..surface import ShellSurface
from .builder import Site, schedule, shell_point

TAU = 2 * np.pi
# 구역 → (x0, x1, y 중심). 가상 배치
ZONES = {"A": (0, 300, 0), "B": (400, 700, 0), "C": (800, 1000, 0), "D": (1050, 1200, 0),
         "E": (1250, 1900, 0), "F": (1440, 1640, 450), "G": (0, 1900, -120)}


# --------------------------------------------------------------------------- 원통 철피 (고로·탱크·열풍로 공통)
def shell_stack(s: Site, axis, courses, n_panel: int, thick: float, mat: str, t0: float, t1: float, zone: str,
                name: str, weld_len: float = 0.5, seams_per_joint: int = 1, weld_lag: float = 0.04):
    """강판 단(course)을 쌓은 원통·원뿔 철피. courses: [(z0, z1, r0, r1), …] 아래부터.

    이음: 같은 단 패널 사이 세로 이음(3G), 위아래 단 사이 원주 이음(2G).
    용접선은 이음 전체가 아니라 로봇 한 대가 한 번에 맡는 길이(weld_len)로 뽑는다.
    """
    ts = schedule(len(courses), t0, t1)
    step = (t1 - t0) / len(courses)
    for k, (z0, z1, r0, r1) in enumerate(courses):
        surface = ShellSurface(np.asarray(axis, float), r0, z0, (r1 - r0) / (z1 - z0))
        off = (k % 2) * TAU / n_panel / 2                          # 세로 이음이 위아래로 이어지지 않게 엇갈린다
        for i in range(n_panel):
            a0, a1 = off + i * TAU / n_panel, off + (i + 1) * TAU / n_panel
            t_on = ts[k] + step * 0.8 * i / n_panel
            s.panel(axis, z0, z1, r0, r1, a0, a1, thick, mat, t_on, f"{name}_c{k}_p{i}")
            ready = ts[k] + step * 0.8 * min(i + 1, n_panel - 1) / n_panel
            for m in range(seams_per_joint):
                zc = z0 + (z1 - z0) * (m + 1) / (seams_per_joint + 1)
                rr = lambda z: r0 + (r1 - r0) * (z - z0) / (z1 - z0)                  # noqa: E731
                za, zb = zc - weld_len / 2, zc + weld_len / 2
                slope = (r1 - r0) / (z1 - z0)
                nrm = np.array([np.cos(a1), np.sin(a1), -slope])
                s.seam(f"{name}_V{k}_{i}_{m}", zone, "3G",
                       [shell_point(axis, za, rr(za), a1), shell_point(axis, zb, rr(zb), a1)], nrm,
                       ready, ready + weld_lag, surface=surface)
            if k + 1 < len(courses):
                da = weld_len / r1
                ac = (a0 + a1) / 2
                arc = np.linspace(ac - da / 2, ac + da / 2, 9)
                ready2 = min(ts[k + 1] + step * 0.8 * (i + 1) / n_panel, 1.0)
                _, z2, _, r2 = courses[k + 1]
                above = ShellSurface(np.asarray(axis, float), r1, z1, (r2 - r1) / (z2 - z1))    # 로봇은 이음 위쪽 단에 선다
                nrm = np.array([np.cos(ac), np.sin(ac), -(surface.slope + above.slope) / 2])
                s.seam(f"{name}_H{k}_{i}", zone, "2G", [shell_point(axis, z1, r1, a) for a in arc],
                       nrm, ready2, ready2 + weld_lag, surface=above)


def dome(s: Site, axis, z, r, h, mat, t_on, rings: int = 5, n: int = 24):
    """반타원 지붕."""
    ang = np.linspace(0, np.pi / 2, rings + 1)
    for a, b in zip(ang[:-1], ang[1:]):
        for i in range(n):
            s.panel(axis, z + h * np.sin(a), z + h * np.sin(b), r * np.cos(a), max(r * np.cos(b), 0.02),
                    i * TAU / n, (i + 1) * TAU / n, 0.02, mat, t_on)


def ring_platform(s: Site, axis, z, r_in, width, t_on, n: int = 28, rail: bool = True):
    """원형 작업 발판 + 난간 + 받침대."""
    for i in range(n):
        a0, a1 = i * TAU / n, (i + 1) * TAU / n
        am, rm = (a0 + a1) / 2, r_in + width / 2
        c = shell_point(axis, z, rm, am)
        R = np.column_stack([[np.cos(am), np.sin(am), 0], [-np.sin(am), np.cos(am), 0], [0, 0, 1]])
        s.box(c, (width, TAU * (r_in + width) / n, 0.06), "galva", t_on, R)
        ro = r_in + width
        p0, p1 = shell_point(axis, z, ro, a0), shell_point(axis, z, ro, a1)
        s.rod(shell_point(axis, z - 1.2, r_in, a0), p0, 0.05, "steel", t_on)
        if rail:
            s.rod(p0, p0 + [0, 0, 1.1], 0.025, "yellow", t_on)
            for h in (0.55, 1.1):
                s.rod(p0 + [0, 0, h], p1 + [0, 0, h], 0.02, "yellow", t_on)


def stair(s: Site, p0, p1, width, mat, t_on, steps: int | None = None):
    """직선 계단. p0 아래, p1 위. 발판 + 막음판(로봇개 발이 빠지지 않게) + 옆판 + 난간."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    rise = p1[2] - p0[2]
    n = steps or max(2, int(round(rise / 0.18)))
    run = np.array([p1[0] - p0[0], p1[1] - p0[1], 0.0])
    L = np.linalg.norm(run); d = run / L
    side = np.array([-d[1], d[0], 0.0])
    R = np.column_stack([d, side, [0, 0, 1]])
    for i in range(n):
        s.box(p0 + d * L * (i + 0.5) / n + [0, 0, rise * (i + 1) / n - 0.02], (L / n + 0.03, width, 0.04), mat, t_on, R)
        s.box(p0 + d * (L * i / n) + [0, 0, rise * (i + 0.5) / n - 0.02], (0.006, width, rise / n), mat, t_on, R)
    for sg in (-1, 1):
        o = side * sg * (width / 2 + 0.03)
        s.rod(p0 + o, p1 + o, 0.06, "steel", t_on)
        s.rod(p0 + o + [0, 0, 1.0], p1 + o + [0, 0, 1.0], 0.025, "yellow", t_on)
        for u in np.linspace(0, 1, max(2, n // 4)):
            q = p0 + (p1 - p0) * u + o
            s.rod(q, q + [0, 0, 1.0], 0.02, "yellow", t_on)


# --------------------------------------------------------------------------- 고로 구역
def blast_furnace(s: Site, at, t0=0.04, t1=0.72, zone="B"):
    """고로 본체: 기초 → 노상 → 보쉬 → 노복 → 샤프트 → 노구. 철피 패널 이음이 용접선이다."""
    x, y = at
    ax = (x, y)
    s.box((x, y, 1.0), (30, 30, 2.0), "concrete", t0)
    s.rod((x, y, 2.0), (x, y, 4.0), 9.5, "concrete", t0 + 0.02)
    prof = [(4, 12, 8.2, 8.2), (12, 16, 8.2, 9.4), (16, 20, 9.4, 9.4), (20, 44, 9.4, 6.4), (44, 48, 6.4, 6.4)]
    courses = []
    for z0, z1, r0, r1 in prof:
        n = max(1, int(round((z1 - z0) / 2.5)))
        for i in range(n):
            f0, f1 = i / n, (i + 1) / n
            courses.append((z0 + (z1 - z0) * f0, z0 + (z1 - z0) * f1, r0 + (r1 - r0) * f0, r0 + (r1 - r0) * f1))
    shell_stack(s, ax, courses, 12, 0.05, "shell", t0 + 0.05, t1 - 0.12, zone, "BF", seams_per_joint=1, weld_lag=0.15)
    zs = [c[1] for c in courses]
    ts = schedule(len(courses), t0 + 0.05, t1 - 0.12)
    # 발판 고리: 아래가 완성되면 따라 올라간다
    for z in np.arange(11, 48, 7.0):
        k = int(np.searchsorted(zs, z))
        r = np.interp(z, [4, 12, 16, 20, 44, 48], [8.2, 8.2, 9.4, 9.4, 6.4, 6.4])
        ring_platform(s, ax, z, r + 0.9, 1.8, min(ts[min(k + 2, len(ts) - 1)] + 0.02, t1))
    # 사각 탑 (노체 지지 구조)
    w = 15.0
    lv = np.arange(2, 58, 8.0)
    tl = schedule(len(lv) - 1, t0 + 0.10, t1 - 0.05)
    cor = [(-w, -w), (w, -w), (w, w), (-w, w)]
    for k in range(len(lv) - 1):
        for i, (cx, cy) in enumerate(cor):
            nx, ny = cor[(i + 1) % 4]
            s.beam((x + cx, y + cy, lv[k]), (x + cx, y + cy, lv[k + 1]), 0.9, 0.9, "primer", tl[k])
            s.beam((x + cx, y + cy, lv[k + 1]), (x + nx, y + ny, lv[k + 1]), 0.8, 0.5, "primer", tl[k] + 0.01)
            s.rod((x + cx, y + cy, lv[k]), (x + (cx + nx) / 2, y + (cy + ny) / 2, lv[k + 1]), 0.16, "primer", tl[k] + 0.015)
            s.rod((x + nx, y + ny, lv[k]), (x + (cx + nx) / 2, y + (cy + ny) / 2, lv[k + 1]), 0.16, "primer", tl[k] + 0.015)
        if k < len(lv) - 2:                                             # 지그재그 계단
            a, b = ((-8, 8) if k % 2 == 0 else (8, -8))
            stair(s, (x + a, y - w - 1.6, lv[k]), (x + b, y - w - 1.6, lv[k + 1]), 1.2, "galva", tl[k] + 0.02, steps=44)
    top = lv[-1]
    for i, (cx, cy) in enumerate(cor):                                  # 노정 장입 설비 탑
        s.beam((x + cx * .6, y + cy * .6, top), (x + cx * .35, y + cy * .35, top + 20), 0.6, 0.6, "primer", t1 - 0.05)
    s.box((x, y, top + 0.3), (2 * w + 2, 2 * w + 2, 0.4), "galva", t1 - 0.06)
    s.box((x, y, top + 20), (12, 12, 1.0), "primer", t1 - 0.04)
    s.box((x, y, top + 23), (9, 9, 5), "cladding", t1 - 0.03)
    s.rod((x, y, 48), (x, y, 52), 4.0, "shell", t1 - 0.08)
    s.rod((x, y, 52), (x, y, top + 12), 2.2, "shell", t1 - 0.07)
    for sg in (-1, 1):                                                  # 가스 상승관·하강관
        s.rod((x + sg * 4, y + 3, 47), (x + sg * 7, y + 5, top + 14), 1.0, "pipe", t1 - 0.05)
        s.rod((x + sg * 7, y + 5, top + 14), (x, y + 8, top + 22), 1.0, "pipe", t1 - 0.05)
    s.rod((x, y + 8, top + 22), (x + 6, y + 42, 26), 1.5, "pipe", t1 - 0.03)
    dc = (x + 6, y + 44)                                                # 제진기
    s.rod((*dc, 12), (*dc, 26), 5.0, "shell", t1 - 0.10)
    for i in range(4):
        a = i * TAU / 4 + 0.4
        s.rod((dc[0] + 4.5 * np.cos(a), dc[1] + 4.5 * np.sin(a), 0), (dc[0] + 4.5 * np.cos(a), dc[1] + 4.5 * np.sin(a), 13), 0.4, "primer", t1 - 0.12)
    # 장입 컨베이어 (경사)
    c0, c1 = np.array([x - 170.0, y - 4, 3]), np.array([x - 6.0, y - 4, top + 19])
    n = 14
    for i in range(n):
        a, b = c0 + (c1 - c0) * i / n, c0 + (c1 - c0) * (i + 1) / n
        tt = t1 - 0.14 + 0.12 * i / n
        d = (b - a) / np.linalg.norm(b - a)
        R = np.column_stack([d, [0, 1, 0], np.cross(d, [0, 1, 0])])
        s.box((a + b) / 2, (np.linalg.norm(b - a), 3.6, 3.0), "cladding", tt, R)
        if 0 < i < n - 1:
            for sg in (-1, 1):
                s.beam((a[0], a[1] + sg * 1.8, 0), (a[0] + 0.01, a[1] + sg * 1.8, a[2] - 1.5), 0.5, 0.4, "primer", tt - 0.02)
            s.rod((a[0], a[1] - 1.8, a[2] * .45), (a[0], a[1] + 1.8, a[2] * .9), 0.12, "primer", tt - 0.02)


def hot_stove(s: Site, at, t0, t1, idx, zone="B"):
    x, y = at
    s.box((x, y, 0.75), (13, 13, 1.5), "concrete", t0)
    c = [(1.5 + 3 * i, 4.5 + 3 * i, 4.6, 4.6) for i in range(11)]
    shell_stack(s, (x, y), c, 8, 0.03, "shell", t0 + 0.03, t1 - 0.05, zone, f"HS{idx}")
    dome(s, (x, y), 34.5, 4.9, 4.5, "shell", t1 - 0.03)
    ring_platform(s, (x, y), 33.8, 4.8, 1.4, t1 - 0.02, n=18)
    s.rod((x, y + 4.4, 8), (x, y + 9, 8), 0.9, "pipe", t1 - 0.02)


def casthouse(s: Site, at, size, t0, t1):
    """주상: 벽을 일부만 세운 큰 지붕 건물."""
    x, y = at
    L, W, H = size
    s.box((x, y, 2.5), (L, W, 5.0), "concrete", t0)
    nx = 7
    xs = np.linspace(x - L / 2 + 1, x + L / 2 - 1, nx)
    for i, xx in enumerate(xs):
        t = t0 + 0.04 + (t1 - t0 - 0.12) * i / nx
        for sg in (-1, 1):
            s.beam((xx, y + sg * (W / 2 - 1), 5), (xx, y + sg * (W / 2 - 1), H), 0.8, 0.6, "primer", t)
        s.beam((xx, y - W / 2, H), (xx, y, H + 5), 0.8, 0.4, "primer", t + 0.02)
        s.beam((xx, y + W / 2, H), (xx, y, H + 5), 0.8, 0.4, "primer", t + 0.02)
    slope = np.arctan2(5, W / 2)
    for sg in (-1, 1):
        R = np.array([[1, 0, 0], [0, np.cos(slope), sg * np.sin(slope)], [0, -sg * np.sin(slope), np.cos(slope)]])
        for i in range(6):
            s.box((x - L / 2 + (i + 0.5) * L / 6, y + sg * W / 4, H + 3.0), (L / 6 - 0.1, np.hypot(W / 2, 5) + 1, 0.15), "roof",
                  t1 - 0.05 + 0.005 * i, R)
        s.box((x, y + sg * W / 2, H - 4), (L, 0.15, 7), "cladding", t1 - 0.03)


# --------------------------------------------------------------------------- 파이프랙
def pipe_rack(s: Site, x0, x1, y, t0, t1, zone="G", bay=8.0, width=10.0, levels=3, detail: bool = True):
    """다층 트러스 + 배관 + 통로 + 계단. 통로 바닥판 맞댐 이음(1G)이 용접선."""
    n = int(round((x1 - x0) / bay))
    xs = np.linspace(x0, x1, n + 1)
    hs = 5.5 + 4.0 * np.arange(levels)
    ts = schedule(n + 1, t0, t0 + (t1 - t0) * 0.6)
    for i, xx in enumerate(xs):
        for sg in (-1, 1):
            s.beam((xx, y + sg * width / 2, 0), (xx, y + sg * width / 2, hs[-1] + 1.0), 0.45, 0.4, "primer", ts[i])
        for h in hs:
            s.beam((xx, y - width / 2, h), (xx, y + width / 2, h), 0.45, 0.3, "primer", ts[i] + 0.01)
        if i < n:
            for sg in (-1, 1):
                for h in hs:
                    s.beam((xx, y + sg * width / 2, h), (xs[i + 1], y + sg * width / 2, h), 0.4, 0.3, "primer", ts[i] + 0.015)
                if detail and i % 3 == 0:
                    s.rod((xx, y + sg * width / 2, 0.3), (xs[i + 1], y + sg * width / 2, hs[0]), 0.09, "primer", ts[i] + 0.015)
    # 배관: 층마다 무작위 지름
    tp = t0 + (t1 - t0) * 0.55
    for k, h in enumerate(hs):
        yy = y - width / 2 + 0.9
        while yy < y + width / 2 - (2.6 if k == 0 else 0.9):
            r = float(s.rng.choice([0.1, 0.15, 0.22, 0.32, 0.45]))
            mat = str(s.rng.choice(["pipe", "pipe", "pipe", "pipe_red", "pipe_blue", "galva"]))
            m = max(1, n // 6)
            for j in range(m):
                a, b = x0 + (x1 - x0) * j / m, x0 + (x1 - x0) * (j + 1) / m
                s.rod((a, yy + r, h + 0.24 + r), (b, yy + r, h + 0.24 + r), r, mat, tp + (t1 - tp - 0.03) * (j / m * 0.7 + k * 0.1))
            yy += 2 * r + 0.25
    # 1층 통로 (로봇개 동선)
    yw = y + width / 2 - 1.2
    h = hs[0] + 0.25
    for i in range(n):
        tw = ts[i] + 0.03
        s.box(((xs[i] + xs[i + 1]) / 2, yw, h + 0.006), (bay - 0.004, 1.8, 0.012), "galva", tw)         # 바닥판 아랫면 = 이음의 루트
        if detail:
            for sg in (-1, 1):
                for hh in (0.55, 1.1):
                    s.rod((xs[i], yw + sg * 0.95, h + hh), (xs[i + 1], yw + sg * 0.95, h + hh), 0.02, "yellow", tw + 0.005)
                s.rod((xs[i], yw + sg * 0.95, h), (xs[i], yw + sg * 0.95, h + 1.1), 0.022, "yellow", tw + 0.005)
        if i:
            s.seam(f"RACK{int(x0)}_W{i}", zone, "1G", [(xs[i], yw - 0.25, h), (xs[i], yw + 0.25, h)], [0, 0, 1], tw, tw + 0.06)
    if detail:
        for xx in (xs[0], xs[-1]):
            sgn = -1 if xx == xs[0] else 1
            stair(s, (xx + sgn * 8.5, yw, 0.0), (xx, yw, h), 1.4, "galva", t0 + (t1 - t0) * 0.6)


# --------------------------------------------------------------------------- 철골 공장동
def steel_hall(s: Site, x0, y0, nx, ny, t0, t1, zone, name, bay=(12.0, 12.0), H=18.0, decks: bool = True, close: bool = True):
    """철골 공장동: 기둥·보·데크. 데크판 맞댐 이음(1G)이 AMR 이 맡는 용접선."""
    xs = x0 + bay[0] * np.arange(nx + 1)
    ys = y0 + bay[1] * np.arange(ny + 1)
    zd = 5.0
    tc = schedule(nx + 1, t0, t0 + (t1 - t0) * 0.5)
    s.box(((xs[0] + xs[-1]) / 2, (ys[0] + ys[-1]) / 2, 0.15), (xs[-1] - xs[0] + 4, ys[-1] - ys[0] + 4, 0.3), "concrete", t0)
    for i, xx in enumerate(xs):
        for j, yy in enumerate(ys):
            edge = j in (0, ny)
            s.beam((xx, yy, 0.3), (xx, yy, H if edge else zd), 0.55, 0.5, "primer", tc[i])
            if j < ny:
                s.beam((xx, yy, zd), (xx, ys[j + 1], zd), 0.6, 0.3, "primer", tc[i] + 0.01)
            if i < nx:
                s.beam((xx, yy, zd), (xs[i + 1], yy, zd), 0.6, 0.3, "primer", tc[i] + 0.015)
                if edge:
                    s.beam((xx, yy, H), (xs[i + 1], yy, H), 0.5, 0.3, "primer", tc[i] + 0.015)
        s.beam((xx, ys[0], H), (xx, (ys[0] + ys[-1]) / 2, H + 4), 0.8, 0.35, "primer", tc[i] + 0.02)
        s.beam((xx, ys[-1], H), (xx, (ys[0] + ys[-1]) / 2, H + 4), 0.8, 0.35, "primer", tc[i] + 0.02)
    if decks:
        td = schedule(nx * ny, t0 + (t1 - t0) * 0.2, t0 + (t1 - t0) * 0.7)
        for i in range(nx):
            for j in range(ny):
                t = td[i * ny + j]
                s.box(((xs[i] + xs[i + 1]) / 2, (ys[j] + ys[j + 1]) / 2, zd + 0.306), (bay[0] - .004, bay[1] - .004, 0.012), "steel", t)
                if j:
                    xm = (xs[i] + xs[i + 1]) / 2
                    for m, dx in enumerate((-3.0, 0.0, 3.0)):
                        s.seam(f"{name}_D{i}_{j}_{m}", zone, "1G", [(xm + dx - .25, ys[j], zd + 0.3), (xm + dx + .25, ys[j], zd + 0.3)],
                               [0, 0, 1], t, t + 0.08)
    if close:
        cx, cy, W = (xs[0] + xs[-1]) / 2, (ys[0] + ys[-1]) / 2, ys[-1] - ys[0]
        a = np.arctan2(4, W / 2)
        for sg in (-1, 1):
            R = np.array([[1, 0, 0], [0, np.cos(a), sg * np.sin(a)], [0, -sg * np.sin(a), np.cos(a)]])
            for i in range(nx):
                s.box(((xs[i] + xs[i + 1]) / 2, cy + sg * W / 4, H + 2.5), (bay[0] - 0.1, np.hypot(W / 2, 4) + 1, 0.12), "roof", t1 - 0.12 + 0.06 * i / nx, R)
                s.box(((xs[i] + xs[i + 1]) / 2, cy + sg * (W / 2 + .4), (H + zd) / 2 + 2), (bay[0] - 0.1, 0.12, H - zd - 4), "cladding", t1 - 0.06 + 0.05 * i / nx)


# --------------------------------------------------------------------------- 탱크·배경
def fuel_tank(s: Site, at, R, H, t0, t1, idx, zone="F"):
    x, y = at
    s.rod((x, y, 0), (x, y, 1.2), R + 2, "concrete", t0)
    n = int(round(H / 2.8))
    c = [(1.2 + H * i / n, 1.2 + H * (i + 1) / n, R, R) for i in range(n)]
    shell_stack(s, (x, y), c, 16, 0.025, "cladding", t0 + 0.04, t1 - 0.06, zone, f"TK{idx}")
    dome(s, (x, y), 1.2 + H, R, R * 0.28, "cladding", t1 - 0.03, rings=4, n=32)


def stockyard(s: Site, x0, x1, y, t0, t1):
    for j, dy in enumerate((-60, -20, 20, 60)):
        xx = x0 + 20
        while xx < x1 - 20:
            h = float(s.rng.uniform(8, 14))
            n = 8
            L = float(s.rng.uniform(30, 60))
            for k in range(n):                                          # 층층이 좁아지는 더미
                f = 1 - (k + 0.5) / n
                s.box((xx + L / 2, y + dy, h * (k + 0.5) / n), (L * (0.55 + 0.45 * f), 26 * f + 1, h / n), "ore" if j % 2 else "coal", t0 + (t1 - t0) * s.rng.random())
            xx += L + 14
        s.box(((x0 + x1) / 2, y + dy + 18, 4), (x1 - x0, 2.0, 1.2), "steel", t0)
    for xx in np.linspace(x0 + 30, x1 - 30, 4):
        s.box((xx, y, 9), (5, 140, 2.5), "yellow", t1)
        for sg in (-1, 1):
            s.beam((xx, y + sg * 66, 0), (xx + 0.01, y + sg * 66, 9), 1.2, 1.0, "yellow", t1)


def stack_chimney(s: Site, at, h, r, t_on):
    x, y = at
    for k in range(6):
        s.rod((x, y, h * k / 6), (x, y, h * (k + 1) / 6), r * (1 - 0.08 * k), "concrete" if k % 2 == 0 else "pipe_red" if k == 5 else "concrete",
              t_on + 0.02 * k)


# --------------------------------------------------------------------------- 단지
def build_site(seed: int = 0) -> Site:
    """가상 단지 전체 (STORYBOARD 1장). 부재 수만 개 → USD 에서는 인스턴싱한다."""
    s = Site(seed)
    blast_furnace(s, (550, 0))
    for i in range(4):
        hot_stove(s, (505 + 17 * i, 62), 0.18 + 0.03 * i, 0.62 + 0.03 * i, i)
    casthouse(s, (600, 0), (56, 44, 22), 0.22, 0.66)
    stack_chimney(s, (590, 95), 80, 3.2, 0.45)
    # 파이프랙: 고로 ↔ 제강 구간만 상세
    pipe_rack(s, 480, 880, -120, 0.15, 0.80)
    pipe_rack(s, 0, 480, -120, 0.35, 0.90, detail=False, zone="G0")
    pipe_rack(s, 880, 1900, -120, 0.40, 0.95, detail=False, zone="G1")
    steel_hall(s, 800, -42, 16, 7, 0.20, 0.85, "C", "STL", H=34)
    steel_hall(s, 1050, -36, 12, 6, 0.30, 0.90, "D", "CST", H=28, decks=False)
    for k, yy in enumerate((-70, 10)):
        steel_hall(s, 1250, yy, 50, 5, 0.25 + 0.05 * k, 0.94, "E", f"HOT{k}", H=20, decks=False)
    for i, (dx, dy) in enumerate([(0, 0), (70, 0), (0, 70), (70, 70)]):
        fuel_tank(s, (1505 + dx, 415 + dy), 24, 28, 0.15 + 0.06 * i, 0.72 + 0.06 * i, i)
    stockyard(s, 0, 300, 20, 0.5, 0.9)
    for xx, yy, h in [(840, 75, 90), (960, 75, 70), (1300, 120, 65), (1600, 120, 65)]:
        stack_chimney(s, (xx, yy), h, 2.8, 0.55)
    for x0, x1, yy in [(-60, 1960, -160), (-60, 1960, 150), (-60, 1960, 340)]:          # 도로
        s.box(((x0 + x1) / 2, yy, 0.02), (x1 - x0, 14, 0.04), "asphalt", 0.0)
    for xx in (350, 750, 1225, 1900):
        s.box((xx, 95, 0.02), (14, 520, 0.04), "asphalt", 0.0)
    return s


# 작업 셀 종류 → (자세, 그 일을 맡는 베이스)
CELLS = {"blast_furnace": ("3G", "spider"), "tank": ("2G", "vacuum"), "deck": ("1G", "amr"), "rack": ("1G", "quadruped")}


def random_cell(seed: int, kind: str | None = None):
    """학습·일괄 시험용 작은 현장 하나. 반환: (Site, progress, 고른 SiteSeam, 베이스 이름).

    위치 오차(±50 mm, ±1도)는 이음마다 들어 있고, 장애물(자재 더미)을 용접선 둘레에 무작위로 놓는다.
    """
    s = Site(seed)
    kind = kind or str(s.rng.choice(list(CELLS)))
    pos, base = CELLS[kind]
    if kind == "blast_furnace":
        r, h = s.rng.uniform(6, 10), 2.5
        taper = s.rng.uniform(-0.12, 0.0)
        shell_stack(s, (0, 0), [(i * h, (i + 1) * h, r + taper * i * h, r + taper * (i + 1) * h) for i in range(4)],
                    int(s.rng.integers(8, 14)), 0.05, "shell", 0.0, 0.9, "cell", "BF")
    elif kind == "tank":
        r = s.rng.uniform(12, 25)
        shell_stack(s, (0, 0), [(i * 2.8, (i + 1) * 2.8, r, r) for i in range(4)], 16, 0.025, "cladding", 0.0, 0.9, "cell", "TK")
    elif kind == "deck":
        steel_hall(s, 0, 0, 3, 3, 0.0, 1.0, "cell", "HALL", close=False)
    else:
        pipe_rack(s, 0, 48, 0, 0.0, 0.9, zone="cell")
    cand = [q for q in s.seams if q.position == pos]
    pick = cand[int(s.rng.integers(len(cand)))]
    progress = float(min((pick.ready + pick.done) / 2, 1.0))
    mid = pick.seam.points.mean(axis=0)
    for _ in range(int(s.rng.integers(0, 6))):                          # 장애물: 용접선에서 1.2 m 보다 멀리
        a, d = s.rng.uniform(0, TAU), s.rng.uniform(1.2, 4.0)
        size = s.rng.uniform(0.2, 0.9, 3)
        if pos == "1G":
            s.box(mid + [d * np.cos(a), d * np.sin(a), size[2] / 2 + 0.02], size, str(s.rng.choice(["yellow", "primer", "concrete"])), 0.0)
    return s, progress, pick, base
