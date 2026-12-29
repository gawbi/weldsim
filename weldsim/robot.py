"""로봇 교체 지점: 팔의 URDF, 링크 이름, 시작 자세를 여기서만 정한다."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .kinematics import SerialChain

URDF = Path(__file__).resolve().parents[1] / "assets" / "opti3" / "opti3.urdf"
BASE_LINK = "link0"
TIP_LINK = "torch_tcp"          # +z = 와이어 방향, 원점에서 CTWD 만큼 앞이 아크 점
Q_HOME = np.array([0.0, -0.5236, 1.7453, 0.0, 0.8727, 0.0])     # 토치가 로봇 앞에서 아래를 향함 (IK 시작값)


def load_chain(urdf: str | Path = URDF) -> SerialChain:
    return SerialChain.from_urdf(str(urdf), BASE_LINK, TIP_LINK)
