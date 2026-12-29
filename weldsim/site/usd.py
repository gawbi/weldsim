"""현장 → USD. pxr 만 있으면 되고 Isaac 창은 필요 없다.

    ~/isaacsim62_env/bin/python -m weldsim.site.usd --seed 0 --out assets/site        # progress 0.0~1.0 을 0.1 간격으로

상자·원기둥은 재질별 PointInstancer 하나로 묶는다 → 부재가 수만 개여도 프림은 수십 개.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .builder import MATERIALS, Site, Structure


def _quat(R: np.ndarray) -> np.ndarray:
    """회전행렬 (N,3,3) → 쿼터니언 (N,4) xyzw. 가장 큰 성분을 골라 나누므로 180도 회전도 안전하다."""
    m = R
    t = np.stack([1 + m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2], 1 - m[:, 0, 0] + m[:, 1, 1] - m[:, 2, 2],
                  1 - m[:, 0, 0] - m[:, 1, 1] + m[:, 2, 2], 1 + m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]], axis=1)
    xy, xz, yz = m[:, 0, 1] + m[:, 1, 0], m[:, 0, 2] + m[:, 2, 0], m[:, 1, 2] + m[:, 2, 1]
    wx, wy, wz = m[:, 2, 1] - m[:, 1, 2], m[:, 0, 2] - m[:, 2, 0], m[:, 1, 0] - m[:, 0, 1]
    rows = np.stack([np.stack([t[:, 0], xy, xz, wx], 1), np.stack([xy, t[:, 1], yz, wy], 1),
                     np.stack([xz, yz, t[:, 2], wz], 1), np.stack([wx, wy, wz, t[:, 3]], 1)], axis=1)
    q = rows[np.arange(len(m)), np.argmax(t, axis=1)]
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def material(stage, path: str, name: str, tint: bool = False):
    """tint: 정점 색(displayColor)을 바탕색으로 (패널마다 조금씩 다른 강판 색)."""
    from pxr import Gf, Sdf, UsdShade
    color, metal, rough = MATERIALS[name]
    m = UsdShade.Material.Define(stage, path)
    s = UsdShade.Shader.Define(stage, path + "/pbr")
    s.CreateIdAttr("UsdPreviewSurface")
    d = s.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
    if tint:
        r = UsdShade.Shader.Define(stage, path + "/color")
        r.CreateIdAttr("UsdPrimvarReader_float3")
        r.CreateInput("varname", Sdf.ValueTypeNames.String).Set("displayColor")
        r.CreateOutput("result", Sdf.ValueTypeNames.Float3)
        d.ConnectToSource(r.ConnectableAPI(), "result")
    else:
        d.Set(Gf.Vec3f(*color))
    s.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metal)
    s.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
    m.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), "surface")
    return m


def instancer(stage, path: str, T: np.ndarray, scale: np.ndarray, shape: str, mat):
    """단위 상자/원기둥을 T·scale 로 늘어놓는다."""
    from pxr import UsdGeom, UsdShade, Vt
    inst = UsdGeom.PointInstancer.Define(stage, path)
    if shape == "box":
        g = UsdGeom.Cube.Define(stage, path + "/proto")
        g.CreateSizeAttr(1.0)
    else:
        g = UsdGeom.Cylinder.Define(stage, path + "/proto")
        g.CreateRadiusAttr(1.0); g.CreateHeightAttr(1.0); g.CreateAxisAttr("Z")
    UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(mat)
    inst.CreatePrototypesRel().SetTargets([g.GetPath()])
    inst.CreateProtoIndicesAttr(Vt.IntArray(len(T), 0))
    inst.CreatePositionsAttr(Vt.Vec3fArray.FromNumpy(T[:, :3, 3].astype(np.float32)))
    inst.CreateOrientationsAttr(Vt.QuathArray.FromNumpy(_quat(T[:, :3, :3]).astype(np.float16)))
    inst.CreateScalesAttr(Vt.Vec3fArray.FromNumpy(scale.astype(np.float32)))
    return inst


def panel_grid(p: dict, n: int = 8, gap_m: float = 0.006):
    """휜 강판 하나의 (점, 사각형 면). 바깥면·안쪽면·네 옆면. 이웃 판과 gap 만큼 띄워 이음이 보이게 한다."""
    g = gap_m / 2 / max(p["r0"], p["r1"])
    a = np.linspace(p["a0"] + g, p["a1"] - g, n + 1)
    z = np.array([p["z0"] + gap_m / 2, p["z1"] - gap_m / 2])
    r = np.array([p["r0"], p["r1"]])
    P = []
    for t in (0.0, p["thick"]):
        for zz, rr in zip(z, r):
            P.append(np.column_stack([p["axis"][0] + (rr - t) * np.cos(a), p["axis"][1] + (rr - t) * np.sin(a), np.full(n + 1, zz)]))
    P = np.vstack(P)
    ob, ot, ib, it = (np.arange(n + 1) + k * (n + 1) for k in range(4))
    quad = lambda u, v: np.column_stack([u[:-1], u[1:], v[1:], v[:-1]])                     # noqa: E731
    F = np.vstack([quad(ob, ot), quad(it, ib), quad(ot, it), quad(ib, ob),
                   [[ob[0], ot[0], it[0], ib[0]], [ob[-1], ib[-1], it[-1], ot[-1]]]])
    return P, F


def panels_mesh(stage, path: str, panels: list[dict], mat, color, rng):
    from pxr import UsdGeom, UsdShade, Vt
    P, F, C, k = [], [], [], 0
    for p in panels:
        a, f = panel_grid(p)
        P.append(a); F.append(f + k); k += len(a)
        C.append(np.repeat((np.array(color) * rng.uniform(0.82, 1.18))[None], len(f), 0))
    m = UsdGeom.Mesh.Define(stage, path)
    P, F, C = np.vstack(P), np.vstack(F), np.vstack(C)
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(P.astype(np.float32)))
    m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(F), 4, np.int32)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(F.astype(np.int32).reshape(-1)))
    m.CreateSubdivisionSchemeAttr("none")
    m.CreateDoubleSidedAttr(True)
    m.CreateDisplayColorPrimvar("uniform").Set(Vt.Vec3fArray.FromNumpy(C.astype(np.float32)))
    UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)
    return m


def write(stage, st: Structure, root: str = "/World/site"):
    """한 시점의 현장을 스테이지에 쓴다."""
    from pxr import UsdGeom
    UsdGeom.Xform.Define(stage, root)
    UsdGeom.Scope.Define(stage, f"{root}/looks")
    mats = {n: material(stage, f"{root}/looks/{n}", n) for n in sorted({*st.box_mat, *st.rod_mat})}
    for n in sorted(set(st.box_mat)):
        k = st.box_mat == n
        instancer(stage, f"{root}/box_{n}", st.box_T[k], st.box_size[k], "box", mats[n])
    for n in sorted(set(st.rod_mat)):
        k = st.rod_mat == n
        sz = st.rod_size[k]
        instancer(stage, f"{root}/rod_{n}", st.rod_T[k], np.column_stack([sz[:, 0], sz[:, 0], sz[:, 1]]), "rod", mats[n])
    rng = np.random.default_rng(0)
    for n in sorted({p["mat"] for p in st.panels}):
        panels_mesh(stage, f"{root}/panel_{n}", [p for p in st.panels if p["mat"] == n],
                    material(stage, f"{root}/looks/{n}_tint", n, tint=True), MATERIALS[n][0], rng)


def bake(site: Site, progress: float, path: str | Path) -> dict:
    from pxr import Usd, UsdGeom
    st = site.at(progress)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).unlink(missing_ok=True)
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    write(stage, st, "/site")
    stage.SetDefaultPrim(stage.GetPrimAtPath("/site"))
    stage.GetRootLayer().customLayerData = {"seed": int(site.seed), "progress": float(progress)}
    stage.GetRootLayer().Save()
    return {"progress": round(progress, 3), "boxes": len(st.box_T), "rods": len(st.rod_T), "panels": len(st.panels),
            "seams_now": len(st.seams), "seams_done": len(st.done)}


def main():
    from .plant import build_site
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[2] / "assets" / "site"))
    a = ap.parse_args()
    site = build_site(a.seed)
    for k in range(11):
        print(bake(site, k / 10, Path(a.out) / f"site_s{a.seed}_p{k * 10:03d}.usdc"), flush=True)


if __name__ == "__main__":
    main()
