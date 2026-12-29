"""URDF → USD 변환 (Isaac Sim 6.2 URDFImporter).

    ~/isaacsim62_env/bin/python -m weldsim.isaac.import_urdf           # assets/opti3.usd
    ~/isaacsim62_env/bin/python -m weldsim.isaac.import_urdf --dog     # assets/dog.usd, assets/dog_train.usd (B2 + OPTi3)

변환 결과는 assets/usd/<로봇이름>/ 에 두고, assets/<이름>.usd 는 그것을 참조하는 얇은 파일이다.
로봇을 바꿀 때는 weldsim/robot.py 를 고치고 이 변환을 다시 돌린다.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from weldsim.robot import URDF  # noqa: E402

# 위치 제어 게인 [Nm/rad, Nm·s/rad]: 가정값. 실제 협동로봇 제어기의 중력 보상을 대신해
# 자중 처짐이 0.1 mm 아래가 되도록 크게 잡았다. 힘은 URDF 의 effort 한계로 제한된다.
STIFFNESS, DAMPING = 1e6, 1e4


def convert(urdf: Path, out: Path, stiffness, damping):
    from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig
    from pxr import Usd, UsdGeom, UsdPhysics
    pkg_dir = out.parent / "usd"
    old = pkg_dir / ET.parse(urdf).getroot().get("name")
    if old.is_dir():                           # 남아 있으면 변환기가 <이름>_1 폴더를 새로 만든다
        shutil.rmtree(old)
    pkg = URDFImporter(URDFImporterConfig(
        urdf_path=str(urdf), usd_path=str(pkg_dir),
        fix_base=False,                        # 이동 베이스에도 쓰므로 고정은 씬에서 (scene.fix_arm_to_world)
        joint_drive_type="force", joint_target_type="position",
        override_joint_stiffness=stiffness, override_joint_damping=damping,
        run_asset_transformer=False,           # 파일 하나로 충분하다
    )).import_urdf()

    out.unlink(missing_ok=True)
    stage = Usd.Stage.CreateNew(str(out))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, f"/{out.stem}").GetPrim()
    stage.SetDefaultPrim(root)
    root.GetReferences().AddReference("./" + os.path.relpath(pkg, out.parent))
    stage.GetRootLayer().Save()
    joints = [p.GetName() for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)]
    print("저장:", out, "| 회전 관절:", joints)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--urdf", default=str(URDF))
    ap.add_argument("--out", default=str(ROOT / "assets" / "opti3.usd"))
    ap.add_argument("--dog", action="store_true", help="로봇개 B2 + OPTi3 합본")
    a = ap.parse_args()

    from weldsim.isaac import app as simapp
    simapp.launch(headless=True)
    if a.dog:
        from weldsim.bases import dog_model as dog
        kp = {".*_joint": dog.KP, "joint[0-9]": STIFFNESS}
        kd = {".*_joint": dog.KD, "joint[0-9]": DAMPING}
        for name, visuals in (("dog", True), ("dog_train", False)):
            urdf = dog.build_urdf(ROOT / "assets" / "usd" / f"{name}.urdf", visuals)
            convert(urdf, ROOT / "assets" / f"{name}.usd", kp, kd)
    else:
        convert(Path(a.urdf).resolve(), Path(a.out).resolve(), STIFFNESS, DAMPING)
    simapp.close()


if __name__ == "__main__":
    main()
