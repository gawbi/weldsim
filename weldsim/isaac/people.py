"""작업자 모델 세우기 (크기 비교용). NVIDIA Isaac 기본 자산의 건설 작업자를 자세만 바꿔 쓴다.

모델 파일은 assets/people/ 에 따로 둔다 (저장소에 넣지 않음: 모델 단독 배포 불가, 만든 영상은 배포 가능).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODELS = ("male_adult_construction_05_new", "male_adult_construction_01_new")       # 둘 다 안전모·조끼 착용

# 자세: (관절, 회전축, 각도[도]) 를 부모부터 차례로. 모델은 -Y 를 보고 양팔을 벌린 자세로 저장돼 있다
_ARMS_DOWN = [("L_Upperarm", "y", 74), ("R_Upperarm", "y", -74), ("L_Forearm", "x", -12), ("R_Forearm", "x", -12)]
POSES = {
    "stand": _ARMS_DOWN,
    "look_up": _ARMS_DOWN + [("Spine02", "x", -5), ("Head", "x", -24)],
    "tablet": [("L_Upperarm", "y", 70), ("R_Upperarm", "y", -70), ("L_Upperarm", "x", -14), ("R_Upperarm", "x", -14),
               ("L_Forearm", "x", -82), ("R_Forearm", "x", -82), ("L_Forearm", "z", -30), ("R_Forearm", "z", 30), ("Head", "x", 22)],
}


def rot(axis: str, deg: float) -> np.ndarray:
    a = np.radians(deg); c, s = np.cos(a), np.sin(a)
    i = "xyz".index(axis); j, k = (i + 1) % 3, (i + 2) % 3
    R = np.eye(3)
    R[j, j], R[j, k], R[k, j], R[k, k] = c, -s, s, c
    return R


def pose_joints(names: list[str], rest: np.ndarray, pose) -> np.ndarray:
    """rest: 관절마다의 뼈대 공간 행렬 (N,4,4, 열벡터 관례). 반환: 자세를 준 뒤의 부모 기준 행렬."""
    idx = {n: i for i, n in enumerate(names)}
    parent = [idx.get(n.rsplit("/", 1)[0], -1) if "/" in n else -1 for n in names]
    turn = {}
    for j, ax, deg in pose:
        turn[j] = rot(ax, deg) @ turn.get(j, np.eye(3))
    world, local = np.empty_like(rest), np.empty_like(rest)
    for i, n in enumerate(names):                       # 부모가 항상 먼저 나온다 (UsdSkel 규칙)
        p = parent[i]
        base = np.eye(4) if p < 0 else world[p]
        l0 = rest[i] if p < 0 else np.linalg.inv(rest[p]) @ rest[i]
        world[i] = base @ l0
        R = turn.get(n.rsplit("/", 1)[-1])
        if R is not None:
            world[i, :3, :3] = R @ world[i, :3, :3]     # 관절 자리를 중심으로, 뼈대 축 기준 회전
        local[i] = np.linalg.inv(base) @ world[i]
    return local


def person(stage, path: str, at, yaw_deg: float, pose: str = "stand", model: int = 0):
    """작업자 한 명. yaw_deg: 바라보는 방위 (0 = +X)."""
    from pxr import Gf, UsdGeom, UsdSkel, Vt
    name = MODELS[model]
    usd = ROOT / "assets" / "people" / name / f"{name}.usd"
    if not usd.exists():
        raise SystemExit(f"작업자 모델이 없습니다: {usd} (NVIDIA Isaac 자산의 People/Characters 에서 받아 둔다)")
    x = UsdGeom.Xform.Define(stage, path)
    x.AddTranslateOp().Set(Gf.Vec3d(*map(float, at)))
    x.AddRotateZOp().Set(float(yaw_deg) + 90.0)
    body = stage.DefinePrim(f"{path}/body")
    body.GetReferences().AddReference(str(usd))
    sk = next(p for p in stage.Traverse() if p.IsA(UsdSkel.Skeleton) and str(p.GetPath()).startswith(f"{path}/"))
    s = UsdSkel.Skeleton(sk)
    names = list(s.GetJointsAttr().Get())
    local = pose_joints(names, np.array(s.GetBindTransformsAttr().Get()).transpose(0, 2, 1), POSES[pose])
    anim = UsdSkel.Animation.Define(stage, f"{sk.GetPath()}/pose")
    anim.CreateJointsAttr(names)
    anim.SetTransforms(Vt.Matrix4dArray([Gf.Matrix4d(*m.T.flatten().tolist()) for m in local]))
    UsdSkel.BindingAPI.Apply(sk).CreateAnimationSourceRel().SetTargets([anim.GetPath()])
    if pose == "tablet":                                # 두 손 사이, 화면은 얼굴 쪽
        from .scene import bind, pbr_material
        from .weld_fx import emissive_material
        W = []
        for n, m in zip(names, local):
            W.append(m if "/" not in n else W[names.index(n.rsplit("/", 1)[0])] @ m)
        hand = np.array([W[k][:3, 3] for k, n in enumerate(names) if n.rsplit("/", 1)[-1] in ("L_Mid1", "R_Mid1")])
        wide = float(np.clip(np.abs(hand[0, 0] - hand[1, 0]) - 0.01, 0.2, 0.36))
        R = rot("x", -35)
        for k, (dz, size, mat) in enumerate([(0.0, (wide, 0.20, 0.012), pbr_material(stage, f"{path}/case_mat", (0.02, 0.02, 0.022), roughness=0.4)),
                                             (0.0065, (wide - 0.02, 0.18, 0.002), emissive_material(stage, f"{path}/screen_mat", (0.9, 1.1, 1.3)))]):
            t = UsdGeom.Cube.Define(stage, f"{path}/tablet_{k}")
            t.CreateSizeAttr(1.0)
            t.AddTranslateOp().Set(Gf.Vec3d(*map(float, hand.mean(axis=0) + R @ [0, 0.03, dz]))); t.AddRotateXOp().Set(-35.0)
            t.AddScaleOp().Set(Gf.Vec3f(*size))
            bind(t.GetPrim(), mat)
    return x
