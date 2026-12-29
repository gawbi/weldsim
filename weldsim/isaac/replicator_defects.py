"""비드 검사용 합성 사진 만들기 (Replicator).

    ~/isaacsim62_env/bin/python -m weldsim.isaac.replicator_defects --takes fixed_floor amr_deck --out logs/defects/train --beads 60 --seed 0

물리 실행(테이크)에서 나온 비드의 표면에 결함을 실제 모양으로 새기고(기공 = 구멍, 언더컷 = 가장자리 골), 카메라와 조명을 바꿔 가며 찍는다.
정답은 파인 꼭짓점을 카메라에 투영한 윤곽이다 → <out>/labels.jsonl. 이것으로 배우는 검출 모델은 weldsim/defect_eye.py.

결함의 색은 비드와 같다. 헷갈릴 만한 것(스패터 알갱이, 비드 물결, 반사)은 정답에 넣지 않는다.
카메라와 등은 검사 장비처럼 한 몸으로 움직인다 (등은 늘 그림 왼쪽). 햇빛은 장마다 방향과 세기가 다르다:
늘 위에서만 비추면 눕힌 판의 비드만 배워서, 세로 판에서 햇빛에 그늘진 가장자리를 언더컷으로 잘못 본다.
검사 카메라에는 가림막이 있다고 본다 (--hood, 바깥 빛의 10 % 만 들어온다). 햇빛이 등만큼 세면 구멍과 볼록한 알갱이의 그늘이 섞인다.
결함 모양·스패터·조명은 가정이고 실제 용접부를 찍어 맞춘 값이 아니다. 융합 불량은 표면에 보이지 않아 넣지 않는다.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
W, H = 1280, 720


def random_dents(length_mm: float, rng) -> list[tuple]:
    """(종류, 크기 mm, 용접선 위치 mm, 옆 위치 -1~1). 서로 12 mm 넘게 떨어뜨린다."""
    at, out = [], []
    for a in rng.uniform(8, length_mm - 8, 60):
        if all(abs(a - b) > 12 for b in at) and len(at) < 10:
            at.append(a)
            out.append(("porosity", float(rng.uniform(0.6, 3.0)), float(a), float(rng.uniform(-0.6, 0.6))) if rng.random() < 0.6
                       else ("undercut", float(rng.uniform(0.4, 1.5)), float(a), float(rng.choice((-1, 1)))))
    return out


def add_spatter(stage, path: str, mesh, normal, rng, n: int = 60):
    """비드와 그 둘레 판에 붙은 작은 쇳물 알갱이."""
    from pxr import Gf, UsdGeom
    from .scene import bind, pbr_material
    UsdGeom.Xform.Define(stage, path)
    mat = pbr_material(stage, f"{path}/mat", (0.25, 0.24, 0.23), 0.8, 0.45)
    P, d = mesh.points, np.array(mesh.depths).sum(0)
    for i in range(n):
        r, c = rng.integers(len(P)), rng.integers(P.shape[1])
        if d[r, c] > 0.02:                                            # 결함 위에 얹으면 정답이 가려진다
            continue
        edge = P[r, -1] - P[r, 0]
        p = P[r, c] if rng.random() < 0.4 else P[r, 0] + edge * (rng.choice((-1, 1)) * rng.uniform(0.6, 2.5) + 0.5) + normal * mesh.rise
        s = UsdGeom.Sphere.Define(stage, f"{path}/s{i:03d}")
        s.CreateRadiusAttr(float(rng.uniform(0.2, 1.0)) / 1000)
        UsdGeom.XformCommonAPI(s).SetTranslate(Gf.Vec3d(*map(float, p)))
        bind(s.GetPrim(), mat)


def project(points: np.ndarray, cam: dict) -> np.ndarray:
    """월드 점 (N,3) → 화소 (N,2). cam: BasicWriter 의 camera_params (행 벡터 규약)."""
    V, P = (np.array(cam[k], float).reshape(4, 4) for k in ("cameraViewTransform", "cameraProjection"))
    c = np.c_[points, np.ones(len(points))] @ V @ P
    return np.column_stack([(c[:, 0] / c[:, 3] + 1) / 2 * W, (1 - c[:, 1] / c[:, 3]) / 2 * H])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--takes", nargs="+", required=True, help="logs/takes 안의 이름")
    ap.add_argument("--out", required=True)
    ap.add_argument("--beads", type=int, default=3, help="결함 배치를 몇 번 바꿀지")
    ap.add_argument("--frames", type=int, default=20, help="배치마다 그림 수")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hood", type=float, default=0.1, help="검사 카메라 가림막을 지나 들어오는 바깥 빛의 비율 (1 = 가림막 없음)")
    a = ap.parse_args()
    from . import app as A
    A.launch(headless=True)
    import cv2
    import omni.replicator.core as rep
    from pxr import Gf, UsdGeom, UsdLux
    from . import scene
    from .weld_fx import draw_bead
    from ..groove import groove_of
    sys.path.insert(0, str(ROOT / "scripts"))
    from check_beads import beads
    rng, out = np.random.default_rng(a.seed), Path(a.out).resolve()
    jobs = [(name, *b) for name in a.takes for b in beads(name)]
    stage = A.new_stage_with_physics()
    scene.add_lights(stage)
    sun = UsdLux.DistantLight.Get(stage, "/World/sun")
    sun.ClearXformOpOrder()
    sun_at = sun.AddTransformOp()
    sky = UsdLux.DomeLight.Get(stage, "/World/sky").GetIntensityAttr()
    sky.Set(sky.Get() * a.hood)
    cam = UsdGeom.Camera.Define(stage, "/World/cam")
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100.0))                  # 기본값은 1 m 부터라 가까운 비드가 잘려 빈 그림이 된다
    cam.CreateFocalLengthAttr(24.0); cam.CreateHorizontalApertureAttr(20.955); cam.CreateVerticalApertureAttr(20.955 * H / W)
    lamp = UsdLux.SphereLight.Define(stage, "/World/lamp")
    lamp.CreateRadiusAttr(0.025)
    bright, cam_at, lamp_at = lamp.CreateIntensityAttr(30000.0), cam.AddTransformOp(), lamp.AddTranslateOp()      # rep.modify 로 옮기면 장마다 그래프가 쌓여 갈수록 느려진다
    writer = rep.WriterRegistry.get("BasicWriter")
    writer.initialize(output_dir=str(out), rgb=True, camera_params=True, image_output_format="jpg")
    writer.attach([rep.create.render_product("/World/cam", (W, H))])
    todo = []                                                            # 그림마다 (테이크, [(종류, 크기, 파인 꼭짓점)])
    for k in range(a.beads):
        name, bead, seam, wps = jobs[k % len(jobs)]
        n = np.asarray(seam.surface_normal, float)
        for p in ("/World/plate", "/World/spatter"):
            if stage.GetPrimAtPath(p):
                stage.RemovePrim(p)
        scene.add_groove_plates(stage, "/World/plate", seam, groove_of(wps))
        length = 1000 * sum(np.linalg.norm(np.diff([s.center for s in bead.segments], axis=0), axis=1))
        dents = random_dents(length, rng)
        mesh = draw_bead(stage, bead, wps, n, dents=dents)
        mesh.rise = groove_of(wps).depth_mm / 1000 - float((mesh.points[0, 0] - seam.points[0]) @ n)
        add_spatter(stage, "/World/spatter", mesh, n, rng)
        marks = [(d[0], d[1], mesh.points[mesh.seen & (z > max(0.08, 0.15 * d[1]))]) for d, z in zip(dents, mesh.depths)]
        for _ in range(a.frames):
            # 열에 여섯은 결함을, 나머지는 아무 데나 본다. 카메라는 비드를 가로로 놓고 0.10~0.16 m 에서 거의 수직으로 본다
            look = marks[rng.integers(len(marks))][2].mean(0) if rng.random() < 0.6 else mesh.points[rng.integers(len(mesh.points)), 48]
            look = look + rng.normal(0, 0.006, 3)
            along = mesh.points[-1, 48] - mesh.points[0, 48]
            x = along + np.tan(rng.normal(0, np.radians(8))) * np.cross(n, along); x /= np.linalg.norm(x)
            z = n + rng.uniform(-0.35, 0.35) * x + rng.uniform(-0.35, 0.35) * np.cross(n, x); z /= np.linalg.norm(z)
            x = x - x @ z * z; x /= np.linalg.norm(x)
            M = np.eye(4); M[:3] = np.column_stack([x, np.cross(z, x), z, look + rng.uniform(0.10, 0.16) * z])
            cam_at.Set(Gf.Matrix4d(*M.T.ravel().tolist()))
            # 등은 카메라 왼쪽에 고정: 구멍은 왼쪽 벽이, 볼록한 알갱이는 오른쪽이 그늘진다. 등이 아무 데나 있으면 사진 한 장으로는 둘을 못 가린다
            lamp_at.Set(Gf.Vec3d(*(look + rng.uniform(0.10, 0.13) * -x + rng.uniform(0.05, 0.08) * z).tolist()))
            bright.Set(float(10 ** rng.uniform(3.8, 4.5)))
            tilt, turn = np.radians(rng.uniform(0, 75)), rng.uniform(0, 2 * np.pi)
            d = np.cos(tilt) * n + np.sin(tilt) * (np.cos(turn) * x + np.sin(turn) * np.cross(n, x)); d /= np.linalg.norm(d)      # 해가 있는 쪽
            sun_at.Set(Gf.Matrix4d(Gf.Rotation(Gf.Vec3d(0, 0, 1), Gf.Vec3d(*d.tolist())), Gf.Vec3d(0)))
            sun.GetIntensityAttr().Set(float(a.hood * 10 ** rng.uniform(2.5, 3.2)))
            rep.orchestrator.step(rt_subframes=8)
            todo.append((name, k, marks))
        print(f"{k + 1}/{a.beads} 배치", flush=True)
    rep.orchestrator.wait_until_complete()
    total = 0
    with (out / "labels.jsonl").open("w", encoding="utf-8") as f:
        for i, (name, k, marks) in enumerate(todo):
            cp, spots = json.loads((out / f"camera_params_{i:04d}.json").read_text()), []
            for kind, size, pts in marks:
                px = project(pts, cp)
                if ((px.max(0) > 0) & (px.min(0) < (W, H))).all():        # cut: 그림 밖으로 잘린 결함 (채점에서 뺀다)
                    cut = bool((px.min(0) < 2).any() or (px.max(0) > (W - 2, H - 2)).any())
                    spots.append({"kind": kind, "size_mm": round(size, 2), "cut": cut, "outline": cv2.convexHull(px.astype(np.float32))[:, 0].round(1).tolist()})
            total += len(spots)
            f.write(json.dumps({"image": f"rgb_{i:04d}.jpg", "take": name, "bead": k, "defects": spots}, ensure_ascii=False) + "\n")
    print(f"{'OK' if total else '실패'}: 그림 {len(todo)}장, 보이는 결함 {total}개 → {out}", flush=True)
    if not total:
        raise RuntimeError("보이는 결함이 하나도 없음 — 카메라 설정 확인")
    A.close()


if __name__ == "__main__":
    main()
