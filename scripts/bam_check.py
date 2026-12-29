"""BAM 다층 용접 실물 단면(Zenodo 21824586, CC BY 4.0)으로 우리 계산을 견준다.

    python3 scripts/bam_check.py <내려받은 폴더>      # *_scan_pre.nc, *_scan_post.nc, experiment_list.csv
    → logs/real/bam_check.json

견주는 것 (시편 5개 WID615·617·630·631·632, 하위 폴더에 풀어도 된다. 30 mm 판, 50° V 홈, 루트 간격 1~2 mm, 6층)
  1. 빈 홈(1층 앞 단면)에서 find_groove 가 홈을 찾는 비율과 잰 틈
  2. 층마다 쌓인 단면적(앞뒤 단면의 차) ÷ 와이어로 들어간 양(송급 속도 × 와이어 단면 ÷ 용접 속도) = 용착 효율. 우리는 100 % 로 계산한다
  3. groove.fill_level 이 예측한 층 높이 − 실제 비드 가운데의 높이 (비드가 볼록한 만큼 차이가 난다)

shortcut: 판이 각변형으로 꺾인 것은 판 윗면을 직선 하나로 맞춰 지운다. 차이가 크면 양쪽 판을 따로 맞춘다.
"""
import csv, json, sys
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from weldsim.groove import VGroove
from weldsim.sensor import find_groove

TOP_MM = 3.0                               # 홈이 좁아진 양은 판 윗면에서 이만큼 아래의 폭으로 잰다 (아직 안 찬 자리여야 한다)
GHOST_MM = 6.0                             # 덧살 높이 지도에서 판 위로 이보다 높은 칸이 있는 단면은 판 위에 다른 것이 걸린 것으로 보고 뺀다 (WID615 x 92 mm: 판 위 12 mm 높이의 물체가 단면 전체에 고르게 찍힘). shortcut: WID615 의 덧살이 약 3 mm 라서 정한 값, 시편마다 덧살 높이로 정해야 한다
GHOST_LOW_MM = 3.0                         # 판보다 이만큼 낮은 칸: 덧살·언더컷으로는 안 나온다 (WID615 x 141~143 mm, 물체 옆에서 판이 5 mm 낮게 찍힘)
ETA = 0.8                                  # 입열 = η·V·I / v, 우리 WPS 와 같은 η
WIRE_MM2 = np.pi * 1.2 ** 2 / 4            # ER70S-6 1.2 mm 두 가닥, 송급 속도는 합친 값을 쓴다
DRAWN = VGroove(depth_mm=30.0, angle_deg=50.0, gap_mm=1.5)   # 논문의 홈: 30 mm, 50°, 틈 1~2 mm


def to_profiles(xyz: np.ndarray, z_up: bool | None = None) -> list[np.ndarray]:
    """(줄, 점, 3) 좌표 → 줄마다 (y 옆, z 깊이 +) 점. 축 이름에 기대지 않고 모양으로 정한다: 한 줄 안에서 거의 안 변하는 축이 이음 방향, 나머지 중 폭이 넓은 축이 옆.
    z_up: z 가 위쪽 + 인지. None 이면 빈 홈이라고 보고 가운데가 낮은지로 정한다 → 덧살이 솟은 단면에서는 틀리므로 같은 시편의 빈 홈에서 정한 값을 넘긴다."""
    spread = np.nanmedian(np.nanstd(xyz, axis=1), axis=0)
    along = int(np.argmin(spread))
    lat, up = sorted({0, 1, 2} - {along}, key=lambda a: -spread[a])
    out = []
    for line in xyz:
        p = line[np.isfinite(line).all(1)][:, [lat, up]]
        out.append(p[np.argsort(p[:, 0])])
    mid = np.concatenate([p for p in out if len(p)])
    c = np.median(mid[:, 0])
    inner = np.abs(mid[:, 0] - c) < 5
    if z_up is None:
        z_up = bool(inner.any() and np.median(mid[inner, 1]) < np.median(mid[~inner, 1]))   # 빈 홈 가운데가 더 낮으면 z 가 위쪽 +
    if z_up:
        out = [p * [1, -1] for p in out]                                     # 깊이를 + 로
    return out, np.array([np.nanmedian(line[:, along]) for line in xyz])


def depth_curve(prof: np.ndarray, grid: np.ndarray, c: float | None = None) -> np.ndarray | None:
    """판 윗면을 왼쪽·오른쪽 따로 직선으로 맞춰 뺀 깊이를 grid 위에 놓는다 (두 판이 반대로 기우는 각변형).
    c: 홈 가운데를 알면 거기서 홈 반폭 + 8 mm 밖만 판으로 본다 (덧살이 넓게 퍼져도 섞이지 않게). 모르면 바깥 25 % 씩.
    한 번 맞추고 0.5 mm 넘게 벗어난 점(스패터, 반사)을 빼고 다시 맞춘다. 판 두께를 넘는 깊이(홈 바닥의 반사로 튄 점)는 버린다."""
    if len(prof) < 50:
        return None
    y, z = prof.T
    if c is None:
        q = np.quantile(y, [0.25, 0.75])
        sides, mid = (y < q[0], y > q[1]), (q[0] + q[1]) / 2
    else:
        out = DRAWN.width(DRAWN.depth_mm) / 2 + 8.0
        sides, mid = (y < c - out, y > c + out), c
    lines = []
    for m in sides:
        m = m & (np.abs(z - np.median(z[m])) < 1.0)                          # 판 위에 놓인 것(WID615 덧살 뒤 단면: 판 위 12 mm 높이의 물체)을 맞춤 전에 뺀다
        if m.sum() < 20:
            return None
        a, b = np.polyfit(y[m], z[m], 1)
        m = m & (np.abs(z - a * y - b) < 0.5)
        lines.append(np.polyfit(y[m], z[m], 1) if m.sum() >= 20 else (a, b))
    (al, bl), (ar, br) = lines
    d = np.where(y < mid, (z - al * y - bl) / np.hypot(1, al), (z - ar * y - br) / np.hypot(1, ar))
    ok = (d < 1.1 * DRAWN.depth_mm) & (np.abs(d - median_filter(d, 15, mode="nearest")) < 1.0)    # 반짝이는 덧살에서 튄 점 (옆 15 점의 중앙값에서 1 mm 넘게). 빼면 덧살 검사 한계가 0.63 → 0.91 mm (그림자 단면을 빼기 전)
    return np.interp(grid, y[ok], d[ok], left=np.nan, right=np.nan)


def center(d: np.ndarray, grid: np.ndarray) -> float:
    """깊이 1 mm 넘는 자리의 가운데 = 홈 가운데."""
    deep = grid[d > 1.0]
    return float((deep.min() + deep.max()) / 2) if len(deep) else float(grid[len(grid) // 2])


def shape(profiles: list[np.ndarray], grid: np.ndarray) -> dict:
    """빈 홈을 직접 잰 모양: 줄마다 두 벽을 깊이 5~20 mm 에서 직선으로 맞춰 개선각, 판 두께 깊이에서의 폭(= 루트 간격), 윗면 폭의 중앙값."""
    ang, gap, top = [], [], []
    for p in profiles:
        d = depth_curve(p, grid)
        if d is None or not np.isfinite(d).any():
            continue
        c = center(d, grid)
        L, R = (grid < c) & (d > 5) & (d < 20), (grid > c) & (d > 5) & (d < 20)
        if L.sum() < 20 or R.sum() < 20:
            continue
        sl, il = np.polyfit(d[L], grid[L], 1)                  # 옆 위치 = 기울기 × 깊이 + 절편
        sr, ir = np.polyfit(d[R], grid[R], 1)
        ang.append(np.degrees(np.arctan(sl) - np.arctan(sr)))       # 왼쪽 벽은 깊을수록 오른쪽(+), 오른쪽 벽은 왼쪽(-)
        D = DRAWN.depth_mm
        gap.append((sr - sl) * D + ir - il)
        top.append(ir - il)
    med = lambda v: float(np.median(v)) if v else float("nan")
    return {"angle_deg": med(ang), "gap_mm": med(gap), "top_width_mm": med(top), "lines": len(ang)}


def width_at(d: np.ndarray, grid: np.ndarray, depth: float) -> float:
    """홈 가운데에서 양옆으로 가며 깊이가 depth 보다 얕아지는 자리 사이의 폭. 교차점은 두 칸 사이를 직선으로 보간한다."""
    c = np.searchsorted(grid, center(d, grid))
    shallow = ~(d > depth)                                                  # nan 도 얕다고 본다
    left, right = np.flatnonzero(shallow[:c]), c + np.flatnonzero(shallow[c:])
    if not len(left) or not len(right):
        return np.nan

    def cross(i, j):                                                        # i 는 얕은 칸, j 는 그 옆의 깊은 칸
        if not (np.isfinite(d[i]) and np.isfinite(d[j])) or d[j] == d[i]:
            return grid[i]
        return grid[i] + (grid[j] - grid[i]) * (depth - d[i]) / (d[j] - d[i])
    return float(cross(right[0], right[0] - 1) - cross(left[-1], left[-1] + 1))


def layer(before: np.ndarray, after: np.ndarray, grid: np.ndarray, half_mm: float, c0: float | None = None) -> tuple[float, float]:
    """한 줄에서 (쌓인 단면적 mm², 가운데 ±2 mm 의 남은 깊이 mm). 홈 가운데 ±half_mm 안만 더한다."""
    d0, d1 = depth_curve(before, grid, c0), depth_curve(after, grid, c0)
    if d0 is None or d1 is None or not np.isfinite(d0).any():
        return np.nan, np.nan, np.nan
    c = center(d0, grid)
    m = np.abs(grid - c) < half_mm
    dy = grid[1] - grid[0]
    area = np.nansum((d0 - d1)[m]) * dy
    mid = np.nanmedian(d1[np.abs(grid - c) < 2])
    return float(area), float(mid), width_at(d0, grid, TOP_MM) - width_at(d1, grid, TOP_MM)


def gaps(profiles: list[np.ndarray], seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """빈 홈의 줄마다 find_groove 로 잰 틈과 개선각. 못 찾은 줄은 nan."""
    rng = np.random.default_rng(seed)
    out = []
    for p in profiles:
        r = find_groove(p, DRAWN, rng, more_gap=1.0) if len(p) else None
        out.append((np.nan, np.nan) if r is None else (r[2], r[4]))
    return tuple(np.array(out).T)


def regap(g: np.ndarray, seen: float) -> np.ndarray:
    """workflow._bevel 과 같은 셈: 도면 각으로 센 틈을 잰 각으로 다시 센다."""
    real = VGroove(depth_mm=DRAWN.depth_mm, angle_deg=seen, gap_mm=DRAWN.gap_mm)
    return g + (DRAWN.width(DRAWN.depth_mm) - DRAWN.gap_mm) - (real.width(real.depth_mm) - real.gap_mm)


def plate_step(profiles: list[np.ndarray], c: float) -> float:
    """두 판의 높이 차 (오른쪽 − 왼쪽, mm): 홈 가운데에서 18~30 mm 떨어진 판 점의 줄마다 중앙값 → 줄들의 중앙값. 깊이가 + 아래쪽이라 왼쪽 깊이 − 오른쪽 깊이."""
    d = []
    for p in profiles[::10]:
        l, r = p[(p[:, 0] > c - 30) & (p[:, 0] < c - 18), 1], p[(p[:, 0] > c + 18) & (p[:, 0] < c + 30), 1]
        if len(l) > 20 and len(r) > 20:
            d.append(np.median(l) - np.median(r))
    return float(np.median(d)) if d else float("nan")


def match(xa: np.ndarray, xb: np.ndarray) -> np.ndarray:
    """b 의 줄마다 이음 방향 위치가 가장 가까운 a 의 줄 번호."""
    o = np.argsort(xa)
    i = np.clip(np.searchsorted(xa[o], xb), 1, len(xa) - 1)
    near = np.where(np.abs(xa[o][i - 1] - xb) < np.abs(xa[o][i] - xb), i - 1, i)
    return o[near]


def check(scans: dict[int, list], rows: list[dict], every: int = 10) -> dict:
    """scans[wid] = [(profiles, x) 1층 앞, 2층 앞, …, 6층 뒤]  rows = experiment_list.csv 의 줄들."""
    res = {}
    for wid, seq in scans.items():
        ends = np.array([(p[0, 0], p[-1, 0]) for p in seq[0][0] if len(p)])
        grid = np.arange(np.median(ends[:, 0]), np.median(ends[:, 1]), 0.05)   # 센서 좌표 그대로 (BAM 은 y 126~224 mm)
        c0 = float(np.median([center(d, grid) for d in (depth_curve(p, grid) for p in seq[0][0][::20]) if d is not None]))   # 빈 홈의 가운데
        r_c = c0
        g, ang = gaps(seq[0][0][::every])
        seen = float(np.nanmedian(ang))
        sh = shape(seq[0][0][::every], grid)
        real = VGroove(depth_mm=DRAWN.depth_mm, angle_deg=sh["angle_deg"], gap_mm=sh["gap_mm"])
        r = {"center_mm": r_c, "measured": sh, "groove_found": float(np.isfinite(g).mean()), "bevel_seen_deg": seen,
             "groove_found_real_angle": float(np.mean([find_groove(q, VGroove(depth_mm=DRAWN.depth_mm, angle_deg=sh["angle_deg"], gap_mm=DRAWN.gap_mm), np.random.default_rng(0), more_gap=1.0) is not None for q in seq[0][0][::every] if len(q)])),
             "gap_regap_mm": [float(np.nanpercentile(regap(g, seen), q)) for q in (5, 50, 95)] if np.isfinite(g).any() else None, "gap_mm": [float(np.nanpercentile(g, q)) for q in (5, 50, 95)] if np.isfinite(g).any() else None,
             "layers": [], "found_by_layer": []}
        seen_g, rng, rng_real = VGroove(depth_mm=DRAWN.depth_mm, angle_deg=seen, gap_mm=DRAWN.gap_mm), np.random.default_rng(0), np.random.default_rng(1)
        for p, _ in seq[:-1]:                                               # 층마다 쌓기 전: 잰 각의 홈으로 찾는 비율과 가운데의 흩어짐 (마지막 층 앞 다시 재기가 실물에서 되는가)
            f = [(find_groove(q, seen_g, rng, more_gap=3.0), q) for q in p[::20]]
            real_g = [find_groove(q, VGroove(depth_mm=DRAWN.depth_mm, angle_deg=sh["angle_deg"], gap_mm=DRAWN.gap_mm), rng_real, more_gap=3.0) for q in p[::20]]   # 가정 실험: 기대 폭을 따로 잰 실제 각으로 셀 때 (폭 허용 검사는 그대로)
            y = [q[0] for q, _ in f if q is not None]
            err = []                                                        # 얕은 홈에서 잰 남은 깊이 − 찾은 가운데 ±2 mm 의 실제 깊이
            for q, prof in f:
                d = depth_curve(prof, grid, c0) if q is not None and np.isfinite(q[3]) else None
                if d is not None:
                    err.append(q[3] - np.nanmedian(d[np.abs(grid - q[0]) < 2]))
            r["found_by_layer"].append({"found": len(y) / len(f), "found_real_angle": float(np.mean([q is not None for q in real_g])), "plate_step_mm": plate_step(p, c0),
                                        "center_sd_mm": float(np.std(y)) if y else None,
                                        "depth_err_mm": [float(np.nanpercentile(err, v)) for v in (5, 50, 95)] if err else None})
        total_pred = total_meas = narrowed = 0.0
        for k in range(len(seq) - 1):
            (pa, xa), (pb, xb) = seq[k], seq[k + 1]
            idx = match(xa, xb)[::every]
            lines = [layer(pa[i], pb[j], grid, DRAWN.width(DRAWN.depth_mm) / 2 + 6, c0) for j, i in zip(range(0, len(pb), every), idx)]
            a, mid, close = np.array(lines).T
            row = next((w for w in rows if int(w["wid"]) == wid and int(w["layer"]) == k + 1), None)
            wfs = float(row.get("wfs_actual") or row["wfs_command_combined"]) if row else np.nan
            pred = WIRE_MM2 * wfs * 1000 / 60 / float(row["wts"]) if row else np.nan
            heat = float(row.get("heat_kj_mm", np.nan)) if row else np.nan
            closed = float(np.nanmedian(close)) if np.nanmedian(mid) > TOP_MM + 2 else np.nan   # 위쪽까지 찼으면 못 잰다
            total_pred += pred
            total_meas += np.nanmedian(a) - (closed * np.nanmedian(mid) if np.isfinite(closed) else 0.0)
            narrowed += closed if np.isfinite(closed) else 0.0
            now = VGroove(depth_mm=real.depth_mm, angle_deg=real.angle_deg, gap_mm=real.gap_mm - narrowed)   # 좁아진 만큼 줄인 홈 (평행 이동으로 본 근사)
            left = float(np.nanmedian(mid))                                 # 이 층을 쌓은 뒤 남은 깊이
            D = DRAWN.depth_mm
            c = closed if np.isfinite(closed) else 0.0
            shift = c * left                                                # 벽 전체가 c 만큼 다가옴
            turn = c / (D - TOP_MM) * (D ** 2 - (D - left) ** 2) / 2        # 바닥을 축으로 돌아 높이에 비례해 다가옴
            area = float(np.nanmedian(a))
            r["layers"].append({"layer": k + 1, "area_mm2": area, "wire_mm2": float(pred), "efficiency": float(area / pred),
                                "efficiency_net": [float((area - shift) / pred), float((area - turn) / pred)],
                                "wfs_m_min": wfs, "heat_kj_mm": heat, "closed_mm": closed, "closed_mm_per_kj": closed / heat,
                                "flat_level_err_mm": float((now.depth_mm - now.fill_level(total_meas)) - np.nanmedian(mid))})
        r["efficiency_all"] = float(total_meas / total_pred)
        res[wid] = r
    return res


def height_map(profiles: list[np.ndarray], x: np.ndarray, c: float, grid: np.ndarray, half_mm: float = 20.0, row_mm: float = 0.5, ends_mm: float = 20.0):
    """덧살 단면들 → 검사 AI 의 높이 지도 (행: 이음 방향 row_mm, 열: 홈 가운데 c 에서 ±half_mm 를 0.5 mm 간격, 판 윗면 위 높이 +). 시작·끝 크레이터 ends_mm 는 뺀다."""
    from weldsim.bead_check import CELL_MM
    Y = np.arange(-half_mm, half_mm + 1e-9, CELL_MM)
    keep = (x > x.min() + ends_mm) & (x < x.max() - ends_mm)
    rows, at = [], []
    for k in np.flatnonzero(keep):
        d = depth_curve(profiles[k], grid, c)
        if d is None:
            continue
        rows.append(-np.interp(c + Y, grid, d))
        at.append(x[k])
    rows, at = np.array(rows), np.array(at)
    bins = np.round((at - at.min()) / row_mm).astype(int)
    out = np.array([np.nanmean(rows[bins == b], axis=0) for b in np.unique(bins)])
    out = np.where(np.isnan(out), np.nanmedian(out, axis=0), out)           # 빠진 점은 같은 자리의 중앙값 (드물다)
    return out, Y, at.min() + row_mm * np.unique(bins)


def cap_check(z: np.ndarray, Y: np.ndarray, seed: int = 0, trials: int = 200) -> dict:
    """실물 덧살로 검사 AI 를 T20 과 같은 순서로: 이음을 네 토막으로 나눠 ①을 외우고 ②로 한계를 정하고, ③④에서 잘못 알림과 새긴 결함을 찾는 비율을 잰다.
    결함 모양은 T20 과 같다 (bead_check.dent): 기공 = 반구 구멍, 언더컷 = 비드 가장자리의 골."""
    from weldsim.bead_check import Bank, dent
    n_all = len(z)
    top = z.max(1)
    on = np.flatnonzero(top > 0.5 * np.median(top))                         # 덧살이 있는 구간 (용접 길이가 스캔보다 짧다)
    trim = int(15.0 / 0.5)                                                  # 그 양 끝에서 15 mm 씩 더 뺀다 (시작·끝 크레이터)
    span = np.zeros(n_all, bool)
    span[on[0] + trim:on[-1] - trim] = True
    odd = (z.max(1) > GHOST_MM) | (z.min(1) < -GHOST_LOW_MM)                   # 판 위에 다른 것이 걸렸거나 그 그림자로 판이 낮게 찍힌 단면
    ghost = np.convolve(odd, np.ones(13), "same") > 0                        # 그 앞뒤 3 mm 도 (물체 가장자리)
    z = z[span & ~ghost]
    q = np.array_split(np.arange(len(z)), 4)
    bank = Bank([z[q[0]]], [z[q[1]]], size=len(q[0]))
    test = z[np.r_[q[2], q[3]]]
    clean = bank.score(test)
    rng = np.random.default_rng(seed)
    edge = np.abs(Y[np.argmax(np.median(test, 0) > 0.3)])                  # 덧살이 판 위로 0.3 mm 넘게 솟기 시작하는 옆 자리 = 비드 가장자리
    found = {}
    for kind, size in (("undercut", 0.25), ("undercut", 0.5), ("porosity", 1.0), ("porosity", 1.5)):
        hit = 0
        for _ in range(trials):
            i = rng.integers(10, len(test) - 10)
            ds = (np.arange(len(test)) - i)[:, None] * 0.5
            if kind == "porosity":
                y0 = rng.uniform(-edge + 3, edge - 3)
                cut = dent(kind, size, ds, Y[None, :] - y0)
            else:
                side = rng.choice([-1, 1])
                cut = dent(kind, size, ds, Y[None, :] - side * edge) * (np.abs(Y) <= edge + 1)[None, :]
            near = np.abs(ds[:, 0]) <= max(size, 2.0)
            hit += bool((bank.score(test - cut)[near] > bank.limit).any())
        found[f"{kind}_{size}"] = hit
    return {"limit_mm": float(bank.limit), "rows": [len(q[0]), len(q[1]), len(test)], "ghost_rows": [int((ghost & span).sum()), int(span.sum())], "false_rows": int((clean > bank.limit).sum()),
            "bead_half_width_mm": float(edge), "found_of": trials, "found": found,
            "cap_top_mm": [float(np.percentile(z.max(1), v)) for v in (5, 50, 95)]}                # 단면마다 가장 높은 덧살 (우리 검사 규칙: 3 mm 넘으면 덧살 과다)


def load(folder: Path) -> tuple[dict, list]:
    import h5py                                                             # 데이터를 읽을 때만 필요
    rows = [w for w in csv.DictReader(open(folder / "experiment_list.csv")) if w["wid"].isdigit()]    # 둘째 줄은 단위
    scans = {}
    for wid in sorted({int(w["wid"]) for w in rows}):
        files = sorted(folder.rglob(f"*{wid}*_scan_pre.nc"), key=lambda f: int(f.name.split("_L")[1].split("_")[0])) + sorted(folder.rglob(f"*{wid}*_scan_post.nc"))
        if files:
            xyz = [np.asarray(h5py.File(f)["coordinates"][:], float) for f in files]
            z_up = bool(np.nanmedian(xyz[0][..., 2]) > np.nanpercentile(xyz[0][..., 2], 10))   # 빈 홈: 판 윗면(대부분의 점)이 아래쪽 10 % 보다 높으면 z 가 위쪽 +
            scans[wid] = [to_profiles(c, z_up) for c in xyz]
    for w in rows:                                                          # 실제 송급과 입열 (파일이 있을 때만)
        found = next(folder.rglob(f"{w['stem']}_process.nc"), None)         # 시편마다 하위 폴더에 풀어도 찾는다
        stem = found.with_name(w["stem"]) if found else folder / w["stem"]
        try:
            pr = h5py.File(f"{stem}_process.nc")
            I = {s: np.nan_to_num(pr[f"current_{s}"][:]) for s in ("leading", "trailing")}
            U = {s: np.nan_to_num(pr[f"voltage_{s}"][:]) for s in ("leading", "trailing")}
            on = I["leading"] > 20
            w["heat_kj_mm"] = ETA * float(np.mean((U["leading"] * I["leading"] + U["trailing"] * I["trailing"])[on])) / 1000 / float(w["wts"])
            wfs = 0.0
            for s in ("leading", "trailing"):
                if Path(f"{stem}_power_source_{s}.nc").exists():
                    ps = h5py.File(f"{stem}_power_source_{s}.nc")
                    W = ps["ACTUAL_WFS"][:]                                 # 변수마다 기록 시각이 달라 전류로 거르지 않고 송급 값 자체로 거른다
                    wfs += float(np.nanmedian(W[W > 1]))
            w["wfs_actual"] = wfs
        except (FileNotFoundError, OSError, KeyError):
            pass
    return scans, rows


if __name__ == "__main__":
    scans, rows = load(Path(sys.argv[1]))
    out = check(scans, rows)
    for wid, seq in scans.items():                                           # 덧살(마지막 층 뒤) 위에서 검사 AI
        ends = np.array([(p[0, 0], p[-1, 0]) for p in seq[0][0] if len(p)])
        grid = np.arange(np.median(ends[:, 0]), np.median(ends[:, 1]), 0.05)
        z, Y, _ = height_map(*seq[-1], out[wid]["center_mm"], grid)
        out[wid]["cap"] = cap_check(z, Y)
        print(wid, "덧살 검사", out[wid]["cap"])
    (ROOT / "logs/real").mkdir(parents=True, exist_ok=True)
    (ROOT / "logs/real/bam_check.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    for wid, r in out.items():
        print(wid, "잰 홈", r["measured"], "홈 찾음", f"{r['groove_found']:.0%}", "틈", r["gap_mm"], "잰 각", r["bevel_seen_deg"], "잰 각으로 다시 센 틈", r["gap_regap_mm"], "층마다 찾음", [f"{l['found']:.0%}" for l in r["found_by_layer"]], "실제 각이면", f"{r['groove_found_real_angle']:.0%}", [f"{l['found_real_angle']:.0%}" for l in r["found_by_layer"]], "고저차", [round(l["plate_step_mm"], 2) for l in r["found_by_layer"]], "효율", f"{r['efficiency_all']:.2f}",
              [f"{l['efficiency']:.2f}({l['efficiency_net'][0]:.2f}~{l['efficiency_net'][1]:.2f})/{l['flat_level_err_mm']:+.1f}/{l['closed_mm']:.2f}mm/{l['heat_kj_mm']:.2f}kJ" for l in r["layers"]])
