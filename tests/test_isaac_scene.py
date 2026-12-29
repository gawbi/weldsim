"""씬 구성 함수 검사. USD 바인딩(pxr)만 필요하고 Isaac Sim 은 띄우지 않는다.

시스템 파이썬에는 pxr 이 없어 건너뛴다:  ~/isaacsim62_env/bin/python tests/test_isaac_scene.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from weldsim.bases.base import frame  # noqa: E402
from weldsim.isaac import scene  # noqa: E402


def test_fix_arm_to_world():
    try:
        from pxr import Usd, UsdGeom, UsdPhysics
    except ImportError:          # 모듈 단위 skip 은 ROS pytest 플러그인과 겹치면 다른 테스트까지 멈춘다
        import pytest
        pytest.skip("pxr 없음")
    stage = Usd.Stage.CreateInMemory()
    # 6.2 변환기와 같은 중첩 구조: 루트 강체에 ArticulationRootAPI
    UsdGeom.Xform.Define(stage, "/World/arm/Geometry")
    link = UsdGeom.Xform.Define(stage, "/World/arm/Geometry/base_link").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(link)
    UsdPhysics.ArticulationRootAPI.Apply(link)

    body = scene.find_arm_root_body(stage, "/World/arm")
    assert body == "/World/arm/Geometry/base_link"
    pose = frame([0.25, 0.45, 0.30], [0, -1, 0], [0, 0, 1])
    scene.fix_arm_to_world(stage, "/World/arm", body, pose)

    roots = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    assert len(roots) == 1 and roots[0].IsA(UsdPhysics.FixedJoint)
    j = UsdPhysics.FixedJoint(roots[0])
    assert not j.GetBody0Rel().GetTargets()
    assert np.allclose(j.GetLocalPos0Attr().Get(), pose[:3, 3])


def test_groove_plates_face_outward():
    """면이 안쪽을 보면 레이저(레이캐스트)가 윗면을 통과한다."""
    try:
        from pxr import Usd, UsdGeom
    except ImportError:
        import pytest
        pytest.skip("pxr 없음")
    from weldsim.groove import VGroove
    from weldsim.seam import Seam
    stage = Usd.Stage.CreateInMemory()
    seam = Seam(np.array([[-0.2, 0, 0.4], [0.2, 0, 0.4]]), [0, 0, 1])
    scene.add_groove_plates(stage, "/plate", seam, VGroove(12, 60))
    for side in ("left", "right"):
        vol = 0.0
        for part in (side, side + "_bevel"):
            m = UsdGeom.Mesh(stage.GetPrimAtPath(f"/plate/{part}"))
            P = np.array(m.GetPointsAttr().Get(), float)
            P = P - P.mean(axis=0)
            for a, b, c, d in np.array(m.GetFaceVertexIndicesAttr().Get()).reshape(-1, 4):
                vol += np.dot(P[a], np.cross(P[b], P[c])) / 6 + np.dot(P[a], np.cross(P[c], P[d])) / 6
        assert np.isclose(vol, 0.8 * (0.3 - 0.5 * 0.012 * np.tan(np.radians(30))) * 0.012, rtol=1e-3), (side, vol)   # 바깥을 보면 +부피


def test_bake_site_usd():
    try:
        from pxr import Usd, UsdGeom
    except ImportError:
        import pytest
        pytest.skip("pxr 없음")
    import tempfile
    from weldsim.site import build_site
    from weldsim.site.usd import bake
    with tempfile.TemporaryDirectory() as d:
        a, b = Path(d) / "a.usda", Path(d) / "b.usda"
        bake(build_site(1), 0.3, a)
        bake(build_site(1), 0.3, b)
        assert a.read_text() == b.read_text()                  # 같은 seed·progress → 같은 파일
        stage = Usd.Stage.Open(str(a))
        n = sum(len(UsdGeom.PointInstancer(p).GetPositionsAttr().Get())
                for p in stage.Traverse() if p.IsA(UsdGeom.PointInstancer))
        st = build_site(1).at(0.3)
        assert n == len(st.box_T) + len(st.rod_T)


def test_puppet_matches_fk():
    """화면의 로봇 토치 끝 = 우리 FK (테이크 재생이 기록과 같은 자세를 그리는지)."""
    usd = Path(__file__).resolve().parents[1] / "assets" / "opti3.usd"
    try:
        from pxr import Usd, UsdGeom
    except ImportError:
        import pytest
        pytest.skip("pxr 없음")
    if not usd.exists():
        print("assets/opti3.usd 없음: import_urdf 를 먼저 실행")
        return
    from weldsim.robot import load_chain
    chain = load_chain()
    stage = Usd.Stage.CreateInMemory()
    bot = scene.RobotPuppet(stage, "/World/opti3", str(usd), chain)
    q, base = np.array([0.3, -0.4, 1.6, 0.2, 0.9, -0.5]), frame([0.25, 0.45, 0.30], [0, -1, 0], [0, 0, 1])
    bot.pose(q, base)
    tip = next(p for p in Usd.PrimRange(bot.root) if p.GetName() == "torch_tcp")
    T = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(tip)).T
    assert np.allclose(T, base @ chain.fk(q), atol=1e-6)


if __name__ == "__main__":
    test_fix_arm_to_world()
    test_groove_plates_face_outward()
    test_bake_site_usd()
    test_puppet_matches_fk()
    print("통과")
