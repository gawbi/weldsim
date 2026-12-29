"""Isaac Sim 6.x 연동 계층.

이 패키지만 Isaac Sim 파이썬(이 PC: ~/isaacsim62_env/bin/python)에서 실행된다.
워크플로우 로직(weldsim.workflow 등)은 그대로 쓰고, 여기서는
  - 씬 구성 (판재, 로봇 USD 배치)            scene.py
  - 팔 구동 + 실제 아크 점 측정 (Executor)   arm_driver.py
  - 비드/결함 시각화                         bead_viz.py
  - 자석발 흡착 (스파이더)                   spider.py
  - 결함 검사용 합성 데이터                  replicator_defects.py
  - 로봇개 걷기·서기, 파이프랙 계단           dog.py (정책 학습: scripts/train_dog.py)
만 담당한다.

[API 확인 상태]
- isaacsim.core.experimental.prims.Articulation:
  set_dof_position_targets / get_dof_positions / get_world_poses — 설치된 6.2.0 소스에서 확인함.
- USD 물리 스키마(pxr.UsdPhysics) 기반 코드는 버전과 무관하게 동작.
- URDF → USD 변환은 import_urdf.py. 변환된 링크는 <로봇>/Geometry/base_link/link1/... 로 중첩된다.
"""
