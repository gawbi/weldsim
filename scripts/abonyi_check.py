"""실물 필릿 비드 겉면의 결 크기를 잰다 (Abonyi 연구실 3D 스캐너 메시, 논문 Sensors 2023 23:2503 CC BY, 데이터 저장소는 라이선스 표시 없음 → 저장소에 넣지 않는다).

    python3 scripts/abonyi_check.py data/abonyi/real-mesh/*.ply      → logs/real/abonyi_check.json

T 이음 양쪽 필릿 비드를 이음 방향으로 0.5 mm 마다 잘라 레이저 단면처럼 만들고, 각 단면을 앞뒤 5 mm 단면들의 중앙값과 견준다.
우리 검사 AI(bead_check)도 정상 단면과 다르게 생긴 자리를 찾으므로, 정상 비드의 이 차이가 검사 한계(0.22 mm, T20)보다 자주 크면 실물에서는 잘못 알린다.
우리 V 홈 맞대기와 모양이 다르고 결함마다의 정답 크기가 없어 보조 자료다.
"""
import json, sys
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))                                                # python3 -I 로 돌려도 weldsim 을 찾게
LIMIT_MM = 0.22          # T20 검사 AI 한계 (벌어진 틈까지 배운 판)
SLICE_MM, BIN_MM, WIN_MM = 0.5, 0.25, 10.0


def load_ply(path: Path) -> np.ndarray:
    """ascii PLY 의 꼭짓점 (N, 3) [mm]."""
    k = n = 0
    with open(path) as f:
        for line in f:
            k += 1
            if line.startswith("element vertex"):
                n = int(line.split()[-1])
            if line.startswith("format") and "ascii" not in line:
                raise ValueError(f"{path}: ascii PLY 만 읽는다")
            if line.startswith("end_header"):
                break
    return np.loadtxt(path, skiprows=k, max_rows=n)


def planes(v: np.ndarray, rng: np.random.Generator, k: int = 10, tol: float = 0.2, min_pts: int = 4000) -> list[tuple[np.ndarray, float, int]]:
    """큰 평면부터 RANSAC 으로 떼어 낸다. (법선, 원점 거리, 점 수). 법선은 가장 큰 성분이 + 가 되게."""
    left, out = np.ones(len(v), bool), []
    for _ in range(k):
        P, best = v[left], None
        for _ in range(300):
            a, b, c = P[rng.choice(len(P), 3, replace=False)]
            n = np.cross(b - a, c - a)
            if np.linalg.norm(n) < 1e-9:
                continue
            n /= np.linalg.norm(n)
            m = int((np.abs(P @ n - n @ a) < tol).sum())
            if best is None or m > best[1]:
                best = (n, m, n @ a)
        n, _, d = best
        m = left & (np.abs(v @ n - d) < tol)
        c = v[m].mean(0)
        n = np.linalg.eigh(np.cov((v[m] - c).T))[1][:, 0]
        n *= np.sign(n[np.argmax(np.abs(n))])
        m = left & (np.abs(v @ n - n @ c) < tol)
        if m.sum() < min_pts:
            break
        out.append((n, float(n @ c), int(m.sum())))
        left &= ~m
    return out


def frame(pl: list, v: np.ndarray) -> dict:
    """바닥판 법선 nb (가장 큰 평면), 세운 판 법선 nw (nb 와 직각인 평면 중 가장 큰 것), 바닥판 안쪽 면, 세운 판 두 옆면."""
    pl = sorted(pl, key=lambda q: -q[2])                                      # RANSAC 은 늘 큰 것부터 떼지는 않는다
    nb = pl[0][0]
    base = [d for n, d, m in pl if abs(n @ nb) > 0.98 and m > 0.3 * pl[0][2]]
    side = [(n, d, m) for n, d, m in pl if abs(n @ nb) < 0.1]
    nw = side[0][0]
    faces = sorted(d * np.sign(n @ nw) for n, d, m in side if abs(n @ nw) > 0.98 and m > 0.5 * side[0][2])[:2]
    s = v @ nw
    web = v[(np.abs(s - faces[0]) < 0.2) | (np.abs(s - faces[1]) < 0.2)] @ nb  # 세운 판 옆면 위의 점 (스캔은 겉면만 찍어 판 속에는 점이 없다)
    inner = min(base, key=lambda d: abs(np.median(web) - d))                   # 세운 판 쪽 바닥판 면
    return {"nb": nb, "nw": nw, "base": inner, "faces": faces}


def profiles(v: np.ndarray, f: dict, side: int) -> tuple[np.ndarray, np.ndarray]:
    """한쪽 비드의 단면들 R[단면, 칸]: 모서리에서 이등분선 방향 거리 r, 칸은 비드 겉면을 가로지르는 위치 t (바닥판 끝 + ~ 세운 판 끝 -)."""
    nb, nw = f["nb"], f["nw"]
    x = (f["faces"][0] - v @ nw) if side < 0 else (v @ nw - f["faces"][1])   # 세운 판 옆면에서 바깥으로
    y = v @ nb - f["base"]                                                     # 바닥판 안쪽 면에서 위로
    t_ax = np.cross(nb, nw)
    u = v @ t_ax
    m = (x > -0.3) & (y > -0.3) & (x < 14) & (y < 14)
    r, t, u = (x[m] + y[m]) / np.sqrt(2), (x[m] - y[m]) / np.sqrt(2), u[m]
    bead = r > np.abs(t) + 0.3                                                 # 판 위의 점은 r = |t|
    r, t, u = r[bead], t[bead], u[bead]
    iu = ((u - u.min()) / SLICE_MM).astype(int)
    it = ((t - t.min()) / BIN_MM).astype(int)
    S, N = np.zeros((iu.max() + 1, it.max() + 1)), np.zeros((iu.max() + 1, it.max() + 1))
    np.add.at(S, (iu, it), r)
    np.add.at(N, (iu, it), 1)
    return np.where(N >= 2, S / np.maximum(N, 1), np.nan), t.min() + BIN_MM * (np.arange(S.shape[1]) + 0.5)


def ripple(R: np.ndarray, ends_mm: float = 5.0) -> np.ndarray:
    """각 단면 − 앞뒤 WIN_MM 단면들의 중앙값 (비드가 천천히 변하는 몫을 지운다). 양 끝(시작·끝 크레이터)은 뺀다."""
    col = np.nanmedian(R, axis=0)
    F = np.where(np.isnan(R), col, R)
    d = R - median_filter(F, size=(int(WIN_MM / SLICE_MM) + 1, 1), mode="nearest")
    e = int(ends_mm / SLICE_MM)
    return d[e:-e]


def stats(d: np.ndarray) -> dict:
    a = np.abs(d[np.isfinite(d)])
    per_slice = np.nanmax(np.abs(d), axis=1)
    return {"cells": int(a.size), "rms_mm": float(np.sqrt(np.mean(a ** 2))), "p99_mm": float(np.percentile(a, 99)), "max_mm": float(a.max()),
            "over_limit_cells": float((a > LIMIT_MM).mean()), "over_limit_slices": float(np.mean(per_slice[np.isfinite(per_slice)] > LIMIT_MM))}


def check(v: np.ndarray, seed: int = 0) -> dict:
    f = frame(planes(v, np.random.default_rng(seed)), v)
    out = {}
    for side, name in ((-1, "left"), (1, "right")):
        R, t = profiles(v, f, side)
        ok = np.isfinite(R).mean(axis=0) > 0.5
        out[name] = {"leg_mm": float(np.ptp(t[ok]) / np.sqrt(2)) if ok.any() else None, "slices": int(R.shape[0]), **stats(ripple(R[:, ok]))}
    return out



def heights(v: np.ndarray, seed: int = 0, ends_mm: float = 5.0) -> dict:
    """양쪽 비드의 높이 지도 (행: 단면, 열: t 를 검사 AI 칸 0.5 mm 로 −10~10 mm, 값: 판 위 높이 r − |t|, 비드 밖은 0)."""
    from weldsim.bead_check import CELL_MM
    T = np.arange(-10, 10 + 1e-9, CELL_MM)
    f, e = frame(planes(v, np.random.default_rng(seed)), v), int(ends_mm / SLICE_MM)
    out = {}
    for side, name in ((-1, "left"), (1, "right")):
        R, t = profiles(v, f, side)
        H = R - np.abs(t)[None, :]
        rows = [np.interp(T, t[np.isfinite(h)], h[np.isfinite(h)], left=0, right=0) for h in H if np.isfinite(h).sum() > 5]
        out[name] = np.array(rows)[e:-e]
    return out


def bank_check(good: dict, others: dict) -> dict:
    """검사 AI 를 실물 필릿에: 좋은 시편의 양쪽 비드를 이음 방향 세 토막으로 나눠 ①을 외우고 ②로 한계를 정하고 ③에서 잘못 알림을 센다.
    다른 시편은 비드마다 한계를 넘는 단면의 수."""
    from weldsim.bead_check import Bank
    parts = {k: np.array_split(np.arange(len(z)), 3) for k, z in good.items()}
    bank = Bank([good[k][parts[k][0]] for k in good], [good[k][parts[k][1]] for k in good], size=10_000)
    res = {"limit_mm": float(bank.limit), "normal_rows": int(sum(len(p[0]) for p in parts.values())),
           "false": {k: [int((bank.score(good[k][parts[k][2]]) > bank.limit).sum()), len(parts[k][2])] for k in good}}
    for name, h in others.items():
        res[name] = {k: [int((bank.score(z) > bank.limit).sum()), len(z)] for k, z in h.items()}
    return res


if __name__ == "__main__":
    vs = {Path(p).stem: load_ply(Path(p)) for p in sys.argv[1:]}
    res = {name: check(v) for name, v in vs.items()}
    good = [n for n in vs if n.startswith("ideal")]                          # 좋은 기준 시편 (파일 이름 ideal_etalon_*)
    if good:
        res["bank"] = bank_check(heights(vs[good[0]]), {n: heights(v) for n, v in vs.items() if n != good[0]})
        print("검사 AI:", res["bank"])
    (ROOT / "logs/real").mkdir(parents=True, exist_ok=True)
    (ROOT / "logs/real/abonyi_check.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    for name, r in res.items():
        if name == "bank":
            continue
        for side, s in r.items():
            print(f"{name:18s} {side:5s} 다리 {s['leg_mm']:.1f} mm  결 RMS {s['rms_mm']:.3f}  99% {s['p99_mm']:.3f}  최대 {s['max_mm']:.3f} mm  "
                  f"한계 {LIMIT_MM} 넘는 칸 {s['over_limit_cells']:.1%}, 단면 {s['over_limit_slices']:.1%}")
