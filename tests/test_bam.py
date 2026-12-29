"""scripts/bam_check.py 를 답을 아는 가짜 BAM 단면으로 확인한다 (실물 파일 없이)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bam_check as bc
from weldsim.groove import VGroove


def fake_scan(groove: VGroove, level: float, rng, lines=40) -> np.ndarray:
    """BAM 모양 (줄, 2048점, xyz), z 위쪽 +, 바닥에서 level 까지 평평하게 찬 홈. 줄 중간중간 빠진 점(nan)."""
    y = np.linspace(-50, 50, 2048)
    depth = np.clip(groove.depth_mm - (np.abs(y) - groove.gap_mm / 2) / groove._tan, 0, groove.depth_mm)
    depth = np.minimum(depth, groove.depth_mm - level)
    out = np.empty((lines, len(y), 3))
    for i in range(lines):
        z = -depth + rng.normal(0, 0.02, len(y)) + 0.01 * y           # 판이 조금 기울어 있다
        z[rng.random(len(y)) < 0.02] = np.nan
        out[i] = np.c_[np.full(len(y), 2.0 * i + rng.normal(0, 0.01)), y, z]
    return out


def test_bam_check_on_known_groove():
    rng = np.random.default_rng(0)
    g = VGroove(depth_mm=30.0, angle_deg=50.0, gap_mm=1.6)
    levels = [0, 4, 9, 15, 21, 26, 30]
    scans = {632: [bc.to_profiles(fake_scan(g, L, rng)) for L in levels]}
    wts = 5.0
    rows = []
    for k in range(6):
        area = g.area_to(levels[k + 1]) - g.area_to(levels[k])
        wfs = area / 0.9 * wts * 60 / 1000 / bc.WIRE_MM2                 # 와이어 양 = 쌓인 양 / 0.9
        rows.append({"wid": "632", "layer": str(k + 1), "wfs_command_combined": str(wfs), "wts": str(wts)})
    r = bc.check(scans, rows, every=4)[632]
    assert r["groove_found"] > 0.9
    assert abs(r["gap_mm"][1] - 1.6) < 0.3
    assert abs(r["efficiency_all"] - 0.9) < 0.03
    for l in r["layers"]:
        assert abs(l["efficiency"] - 0.9) < 0.05, l
        assert abs(l["flat_level_err_mm"]) < 0.3, l


def fake_tee(rng, ripple=0.1, bump=0.0):
    """T 이음: 바닥판(안쪽 면 y=0, 바깥 면 y=-8), 세운 판(옆면 x=±2.5), 양쪽 필릿(다리 7 mm). 비드 겉면에 이음 방향 2 mm 주기의 결과 한 자리 혹."""
    import abonyi_check  # noqa: F401  (경로 확인)
    z = rng.uniform(0, 60, 400_000)
    pts = [np.c_[rng.uniform(-35, 35, len(z)), np.zeros(len(z)), z], np.c_[rng.uniform(-35, 35, len(z)), np.full(len(z), -8.0), z]]
    for s in (-1, 1):
        y = rng.uniform(0, 60, 150_000)
        pts.append(np.c_[np.full(len(y), 2.5 * s), y, rng.uniform(0, 60, len(y))])
        t, zz = rng.uniform(-4.9, 4.9, 150_000), rng.uniform(0, 60, 150_000)
        r = 7 / np.sqrt(2) + 0.5 * (1 - (t / 4.95) ** 2) + ripple * np.sin(2 * np.pi * zz / 2.0)
        if s > 0:
            r += bump * np.exp(-((zz - 30) ** 2 + t ** 2) / 0.5)
        x, yy = (r + t) / np.sqrt(2), (r - t) / np.sqrt(2)
        pts.append(np.c_[s * (2.5 + x), yy, zz])
    return np.vstack(pts) + rng.normal(0, 0.01, (sum(len(p) for p in pts), 3))


def test_abonyi_check_on_known_tee():
    import abonyi_check as ac
    res = ac.check(fake_tee(np.random.default_rng(0), ripple=0.1, bump=1.0))
    for side in ("left", "right"):
        assert abs(res[side]["leg_mm"] - 7.0) < 0.8, res
    assert 0.06 < res["left"]["rms_mm"] < 0.12 and res["left"]["max_mm"] < 0.3, res        # 결 0.1 mm 의 사인 → RMS 0.07
    assert res["right"]["max_mm"] > 0.7, res                                                 # 혹 1 mm 는 결보다 크게 드러난다

    good = ac.heights(fake_tee(np.random.default_rng(1), ripple=0.1))
    b = ac.bank_check(good, {"bump": ac.heights(fake_tee(np.random.default_rng(2), ripple=0.1, bump=1.0))})
    assert b["limit_mm"] < 0.5 and all(f[0] <= 2 for f in b["false"].values()), b             # 결만 있는 좋은 비드는 거의 안 짚는다
    assert b["bump"]["right"][0] >= 1 and b["bump"]["left"][0] <= 2, b                        # 혹이 있는 쪽만 짚는다


def test_cap_check_skips_objects_and_finds_holes():
    """매끈한 덧살 (가운데 3 mm, 결 0.02 mm) + 판 위 12 mm 물체가 걸린 구간 → 물체 단면은 빠지고, 한계가 작고, 1.5 mm 기공은 거의 다 찾는다."""
    rng = np.random.default_rng(3)
    Y = np.arange(-20, 20.001, 0.5)
    z = np.clip(3.0 * (1 - (Y / 18.0) ** 2), 0, None)[None, :] + rng.normal(0, 0.02, (600, len(Y)))
    z[300:320, :8] = 12.0
    r = bc.cap_check(z, Y, trials=40)
    assert r["ghost_rows"][0] >= 20
    assert r["limit_mm"] < 0.2
    assert r["found"]["porosity_1.5"] >= 36
