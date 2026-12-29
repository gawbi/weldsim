"""카메라 사진에서 비드의 표면 결함 찾기: 합성 사진으로 배운 작은 신경망(U-Net, 화소마다 기공·언더컷 확률).

    ~/isaacsim62_env/bin/python -m weldsim.defect_eye --train logs/defects/train      # assets/defect_eye/net-v1.pt
    ~/isaacsim62_env/bin/python -m weldsim.defect_eye --eval logs/defects/test        # logs/defects/eval.jsonl, renders/stills/defect_eye.png

사진은 isaac/replicator_defects.py 가 만든다. 배운 테이크와 시험하는 테이크가 다르다.
견줄 기준은 학습 없는 방법(둘레보다 어두운 작은 얼룩 찾기)이고, 두 방법 모두 한계값을 배우지 않은 검증 사진에서 같은 조건
(잘못 알린 곳이 사진당 FALSE_PER_IMAGE 이하)으로 정한다.

**합격 판정에는 쓰지 않는다** (판정은 inspection.py 의 규칙). 사진도 결함 모양도 합성이라 실제 용접부에서의 성능은 알 수 없다.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .stripe import _net

ROOT = Path(__file__).resolve().parents[1]
NET = ROOT / "assets" / "defect_eye" / "net-v1.pt"
KINDS = ("porosity", "undercut")
CROP, NEAR_PX, MIN_PX = 256, 4, 6                       # 학습 조각 크기 / 이만큼 빗나가도 맞춘 것으로 / 이보다 작은 얼룩은 버린다
FALSE_PER_IMAGE = 0.1                                    # 종류마다
SIZES = {"porosity": (0.6, 1.0, 1.5, 2.0, 3.0), "undercut": (0.4, 0.7, 1.0, 1.5)}


def load(folder: str | Path) -> tuple[np.ndarray, list[dict]]:
    """(흑백 사진 (N,H,W) uint8, 라벨)."""
    import cv2
    folder = Path(folder)
    rows = [json.loads(x) for x in (folder / "labels.jsonl").open(encoding="utf-8")]
    return np.stack([cv2.imread(str(folder / r["image"]), cv2.IMREAD_GRAYSCALE) for r in rows]), rows


def mask(defects: list[dict], shape, grow: int = 1) -> np.ndarray:
    """종류마다 결함 윤곽을 칠한 그림 (2,H,W)."""
    import cv2
    out = np.zeros((len(KINDS), *shape), np.uint8)
    for d in defects:
        poly = np.round(np.array(d["outline"])).astype(np.int32)
        cv2.fillPoly(out[KINDS.index(d["kind"])], [poly], 1)
        cv2.polylines(out[KINDS.index(d["kind"])], [poly], True, 1, grow)
    return out


def split(rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """배우는 사진과 검증 사진의 번호. 같은 결함 배치의 사진이 양쪽에 갈리지 않게 배치 단위로 나눈다."""
    val = np.array([r["bead"] % 6 == 5 for r in rows])
    return np.flatnonzero(~val), np.flatnonzero(val)


def train(folder: str, steps: int = 5000, batch: int = 16, seed: int = 0):
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    rng, (X, rows) = np.random.default_rng(seed), load(folder)
    use, _ = split(rows)
    masks = [mask(r["defects"], X.shape[1:]) for r in rows]
    net, (h, w) = _net(16, len(KINDS)).to(dev), X.shape[1:]
    opt = torch.optim.Adam(net.parameters(), 2e-3)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(5.0, device=dev))
    for k in range(steps):
        x, y = [], []
        for i in rng.choice(use, batch):
            c = rng.uniform((0, 0), (w, h))
            if rows[i]["defects"] and rng.random() < 0.6:                              # 결함이 들어가는 조각을 더 자주
                c = np.mean(rows[i]["defects"][rng.integers(len(rows[i]["defects"]))]["outline"], axis=0) + rng.uniform(-90, 90, 2)
            a, b = (int(np.clip(v - CROP // 2, 0, m - CROP)) for v, m in zip(c, (w, h)))
            im, m = X[i, b:b + CROP, a:a + CROP].astype(np.float32) / 255, masks[i][:, b:b + CROP, a:a + CROP]
            im = np.clip(im ** rng.uniform(0.7, 1.4) * rng.uniform(0.7, 1.3) + rng.normal(0, rng.uniform(0, 0.03), im.shape), 0, 1)
            f = rng.random() < 0.5                                                      # 위아래로만 뒤집는다. 등이 왼쪽에 있다는 것이 구멍과 알갱이를 가르는 단서다
            x.append((im[::-1] if f else im).copy()); y.append((m[:, ::-1] if f else m).copy())
        loss = loss_fn(net(torch.from_numpy(np.stack(x)[:, None].astype(np.float32)).to(dev)), torch.from_numpy(np.stack(y).astype(np.float32)).to(dev))
        opt.zero_grad(); loss.backward(); opt.step(); plan.step()
        if k % 250 == 0 or k == steps - 1:
            print(f"{k}/{steps} 손실 {loss.item():.4f}", flush=True)
    NET.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in net.state_dict().items()}, NET)
    print("저장:", NET)


class Eye:
    """신경망: 사진 → 종류마다 화소 확률 (2,H,W)."""
    def __init__(self, path: str | Path = NET):
        import torch
        self.torch, self.net, self.dev = torch, _net(16, len(KINDS)), "cuda" if torch.cuda.is_available() else "cpu"
        self.net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.net.eval().to(self.dev)

    def __call__(self, image: np.ndarray) -> np.ndarray:
        with self.torch.no_grad():
            return self.torch.sigmoid(self.net(self.torch.from_numpy(image.astype(np.float32) / 255)[None, None].to(self.dev)))[0].cpu().numpy()


def dark_spots(image: np.ndarray) -> np.ndarray:
    """학습 없이: 둘레보다 어두운 정도 (0~1). 종류는 가리지 못하므로 한 장만 낸다."""
    import cv2
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))
    return cv2.morphologyEx(cv2.GaussianBlur(image, (0, 0), 1.2), cv2.MORPH_BLACKHAT, kernel)[None].astype(np.float32) / 255


def blobs(prob: np.ndarray, limit) -> list[tuple[int, np.ndarray]]:
    """한계를 넘은 얼룩들: (종류 번호, 얼룩 그림)."""
    import cv2
    out = []
    for c, (p, lim) in enumerate(zip(prob, np.broadcast_to(limit, len(prob)))):
        n, lab, stat, _ = cv2.connectedComponentsWithStats((p > lim).astype(np.uint8))
        out += [(c, lab == i) for i in range(1, n) if stat[i, cv2.CC_STAT_AREA] >= MIN_PX]
    return out


def judge(prob: np.ndarray, defects: list[dict], limit) -> tuple[list[bool], list[bool], int]:
    """(결함마다 찾았나, 결함마다 종류도 맞았나, 잘못 알린 곳 수). limit: 하나 또는 종류마다 하나."""
    import cv2
    near = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * NEAR_PX + 1,) * 2)
    zones = [cv2.dilate(mask([d], prob.shape[1:]).max(0), near).astype(bool) for d in defects]
    hit, right, false = [False] * len(defects), [False] * len(defects), 0
    for c, b in blobs(prob, limit):
        on = [i for i, z in enumerate(zones) if (z & b).any()]
        for i in on:
            hit[i] = True
            right[i] |= KINDS[c] == defects[i]["kind"]
        false += not on
    return hit, right, false


def pick_limits(read, X, rows, idx) -> list[float]:
    """검증 사진에서 잘못 알린 곳이 종류마다 사진당 FALSE_PER_IMAGE 이하가 되는 가장 낮은 한계 (종류마다 하나)."""
    probs, out = [read(X[i]) for i in idx], []
    for c in range(len(probs[0])):
        for limit in (*np.arange(0.05, 0.95, 0.05), 0.97, 0.98, 0.99, 0.995):
            if sum(judge(p[c:c + 1], rows[i]["defects"], limit)[2] for p, i in zip(probs, idx)) <= FALSE_PER_IMAGE * len(idx):
                break
        out.append(round(float(limit), 3))
    return out


def evaluate(train_dir: str, test_dir: str):
    import torch
    torch.set_num_threads(16)
    Xt, rt = load(train_dir)
    X, rows = load(test_dir)
    val, readers = split(rt)[1], {"어두운 얼룩": dark_spots, "신경망": Eye()}
    limits = {k: pick_limits(r, Xt, rt, val) for k, r in readers.items()}
    del Xt
    with (ROOT / "logs" / "defects" / "eval.jsonl").open("w", encoding="utf-8") as f:
        for name, read in readers.items():
            got, false = [], 0
            for x, r in zip(X, rows):
                hit, right, n = judge(read(x), r["defects"], limits[name])
                got += [(d["kind"], d["size_mm"], h, k) for d, h, k in zip(r["defects"], hit, right) if not d["cut"]]
                false += n
            bins = {kind: {f"{a}~{b}": [sum(h for k, s, h, _ in got if k == kind and a <= s < b), sum(k == kind and a <= s < b for k, s, *_ in got)]
                           for a, b in zip(e, e[1:])} for kind, e in SIZES.items()}
            row = {"reader": name, "limit": limits[name], "images": len(rows), "takes": sorted({r["take"] for r in rows}), "defects": len(got),
                   "found": sum(g[2] for g in got), "right_kind": sum(g[3] for g in got) if name == "신경망" else None, "false_alarms": false, "by_size_mm": bins}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(json.dumps(row, ensure_ascii=False), flush=True)
    return limits


def picture(test_dir: str, limit, n: int = 6):
    """시험 사진 몇 장에 찾은 자리(빨강 = 기공, 주황 = 언더컷)와 정답 윤곽(초록)을 그린다."""
    import cv2
    X, rows = load(test_dir)
    eye, tiles = Eye(), []
    for i in np.linspace(0, len(rows) - 1, n).astype(int):
        im = cv2.cvtColor(X[i], cv2.COLOR_GRAY2BGR)
        for d in rows[i]["defects"]:
            c = np.mean(d["outline"], axis=0)
            r = np.linalg.norm(np.array(d["outline"]) - c, axis=1).max() + 8
            cv2.circle(im, tuple(np.round(c).astype(int).tolist()), round(float(r)), (90, 220, 90), 2, cv2.LINE_AA)
        for c, b in blobs(eye(X[i]), limit):
            y, x = np.nonzero(b)
            cv2.rectangle(im, (int(x.min()) - 5, int(y.min()) - 5), (int(x.max()) + 5, int(y.max()) + 5), ((60, 60, 255), (0, 150, 255))[c], 2)
        tiles.append(cv2.resize(im, (960, 540), interpolation=cv2.INTER_AREA))
    out = ROOT / "renders" / "stills" / "defect_eye.png"
    cv2.imwrite(str(out), np.vstack([np.hstack(tiles[k:k + 2]) for k in range(0, n, 2)]))
    print("저장:", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", metavar="폴더")
    ap.add_argument("--eval", metavar="폴더")
    ap.add_argument("--learned", default=str(ROOT / "logs" / "defects" / "train"), help="배운 사진 폴더 (한계값을 정하는 검증 사진이 여기 있다)")
    ap.add_argument("--steps", type=int, default=5000)
    a = ap.parse_args()
    if a.train:
        train(a.train, a.steps)
    if a.eval:
        picture(a.eval, evaluate(a.learned, a.eval)["신경망"])
