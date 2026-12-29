"""결함 표시 (물리 없음, 보기용 지오메트리). 비드 표면은 weld_fx.py 가 그린다.

결함은 종류별 색의 작은 구로 표시한다.
Replicator 데이터 생성 때는 결함 프림에 시맨틱 라벨을 붙여 바운딩박스/세그멘테이션 정답을 만든다.
"""

from __future__ import annotations

import numpy as np

from ..bead import Bead

DEFECT_COLORS = {
    "porosity": (0.05, 0.05, 0.05),
    "undercut": (0.2, 0.2, 0.6),
    "lack_of_fusion": (0.6, 0.1, 0.1),
    "crack": (0.9, 0.9, 0.1),
    "excess_reinforcement": (0.3, 0.6, 0.3),
}


def draw_defects(stage, bead: Bead, root: str = "/World/defects", surface_normal=(0, 0, 1),
                 label_defects: bool = True):
    from pxr import Gf, UsdGeom, Vt
    UsdGeom.Xform.Define(stage, root)
    n = np.asarray(surface_normal, float)
    for k, d in enumerate(bead.defects):
        sp = UsdGeom.Sphere.Define(stage, f"{root}/defect_{k:04d}_{d.kind}")
        sp.CreateRadiusAttr(d.size_mm / 2000.0)
        sp.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(*DEFECT_COLORS.get(d.kind, (1, 0, 1)))]))
        near = min(bead.segments, key=lambda g: np.linalg.norm(g.center - d.position), default=None)
        h = 0.0 if near is None else near.height_m                       # 결함 위치는 그 층의 바닥선 기준 → 표면으로 (층마다 높이가 다르다)
        UsdGeom.XformCommonAPI(sp).SetTranslate(Gf.Vec3d(*(d.position + n * h).tolist()))
        if label_defects:
            add_semantic_label(sp.GetPrim(), d.kind)


def add_semantic_label(prim, label: str):
    from isaacsim.core.experimental.utils.semantics import add_labels     # 6.2.0 소스 확인
    add_labels(prim, labels=label, taxonomy="class")


def clear(stage, root: str = "/World/defects"):
    if stage.GetPrimAtPath(root):
        stage.RemovePrim(root)
