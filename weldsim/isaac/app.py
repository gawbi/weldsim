"""SimulationApp 실행과 스테이지 기본 설정.

반드시 다른 omni/isaacsim 모듈을 import 하기 전에 launch() 를 먼저 호출해야 한다.
"""

from __future__ import annotations

import os
import sys
import traceback

_app = None
before_step: list = []   # 매 프레임 물리보다 먼저 부르는 함수들 (흡착력 갱신 등)

PHYSICS_DT = 1 / 120
FRAME_DT = 1 / 60        # step() 한 번 = 이만큼의 시뮬 시간 (물리 2 스텝 + 렌더 1 장)


def launch(headless: bool = False):
    global _app
    if _app is None:
        from isaacsim import SimulationApp          # Isaac Sim 4.x~6.x 공통 진입점
        _app = SimulationApp({"headless": headless})
        sys.excepthook = _die
    return _app


def _die(*err):
    """Kit 은 파이썬이 예외로 죽어도 종료 코드 0 을 돌려준다 → 실패가 실패로 보이게 바로 끝낸다."""
    traceback.print_exception(*err)
    sys.stderr.flush(); sys.stdout.flush()
    os._exit(1)


def app():
    if _app is None:
        raise RuntimeError("launch() 를 먼저 호출")
    return _app


def new_stage_with_physics(gravity=(0.0, 0.0, -9.81), dt: float = PHYSICS_DT):
    import omni.usd
    from isaacsim.core.rendering_manager import RenderingManager
    from isaacsim.core.simulation_manager import SimulationManager
    from pxr import Gf, UsdGeom, UsdPhysics, PhysxSchema

    omni.usd.get_context().new_stage()
    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    scene = UsdPhysics.Scene.Define(stage, "/World/physicsScene")
    g = Gf.Vec3f(*gravity)
    scene.CreateGravityDirectionAttr(g.GetNormalized())
    scene.CreateGravityMagnitudeAttr(g.GetLength())
    physx = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
    physx.CreateTimeStepsPerSecondAttr(int(round(1 / dt)))
    SimulationManager.set_device("cpu")        # 로봇 1대는 CPU 물리가 빠르고 VRAM 을 안 쓴다
    RenderingManager.set_dt(FRAME_DT)
    return stage


def play():
    import omni.timeline
    omni.timeline.get_timeline_interface().play()


def sim_time() -> float:
    from isaacsim.core.simulation_manager import SimulationManager
    return SimulationManager.get_simulation_time()


def step(n: int = 1):
    """앱을 n 프레임 진행 (시뮬 시간 n·FRAME_DT)."""
    a = app()
    for _ in range(n):
        for f in before_step:
            f()
        a.update()


def close():
    global _app
    if _app is not None:
        _app.close()
        _app = None
