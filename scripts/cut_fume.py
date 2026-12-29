"""나눈 화면 컷 K-S10: 같은 용접을 흡입을 끈 모습(왼쪽)과 켠 모습(오른쪽)으로 나란히.

    shots K-S9 --take logs/takes/amr_column.npz --spp 64                  # 켠 모습
    shots K-S9 --take logs/takes/amr_column.npz --spp 64 --no-extract     # 끈 모습 (K-S9_off.mp4, 첫 컷만)
    python3 scripts/cut_fume.py                                           # renders/K-S10.mp4
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.cut_demo import FPS, ROOT, H, W, frames  # noqa: E402
from weldsim import hud  # noqa: E402
from weldsim.isaac.camera import VideoWriter  # noqa: E402

q, out = W // 4, VideoWriter(ROOT / "renders" / "K-S10.mp4", (W, H), FPS)
for off, on in zip(frames("K-S9_off", 0.0, 3.0), frames("K-S9", 0.0, 3.0)):
    img = np.hstack([off[:, q:3 * q], on[:, q:3 * q]])
    img[:, 2 * q - 1:2 * q + 1] = 235
    out.add(hud.label(hud.label(img, "흡입 끔", 0.0), "흡입 켬", 0.5))
out.close()
(ROOT / "renders" / "K-S10.hud.jsonl").write_text((ROOT / "renders" / "K-S9.hud.jsonl").read_text().splitlines()[0] + "\n")      # 글자 없는 컷: 내내 용접 중이라고 mix_demo 에 알린다
