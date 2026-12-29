"""로봇개 물리 실행에서 추적기와 학습 정책을 견준다. 숫자는 실행 기록(jsonl)에서 읽는다.

    python scripts/compare_guides.py          # logs/takes/quadruped_rack_{tracker,policy}<시드>.npz
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from weldsim.take import load_take            # noqa: E402

print(f"{'':10s} {'자격':>7s} {'패스1':>7s} {'패스2':>7s} {'전체 RMS':>8s} {'최대':>6s}  합격  추적기로 되돌린 비율 / 가장 크게 벗어난 값")
for p in sorted((ROOT / "logs" / "takes").glob("quadruped_rack_*[a-z][0-9].npz"), key=lambda p: (p.stem[-1], p.stem), reverse=False):
    ev = [json.loads(line) for line in (ROOT / load_take(p)["meta"]["record"]).open()]
    w = [e for e in ev if e["step"] == "WELD"][:2]
    q, i = (next(e for e in ev if e["step"] == s) for s in ("QUALIFY", "INSPECT"))
    back = " ".join(f"{e['policy_fallback_ratio']:.1%}/{e['policy_dev_max_mm']:.2f}" for e in [q, *w] if "guide" in e)
    print(f"{p.stem[15:]:10s} {q['rms_mm']:7.3f} {w[0]['rms_mm']:7.3f} {w[1]['rms_mm']:7.3f} {i['rms_mm']:8.3f} {i['max_mm']:6.2f}  {'O' if i['passed'] else 'X ' + str(i['reasons'])}   {back}")
