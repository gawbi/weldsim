"""아크 빛 속에서 레이저 줄 읽기: 줄 레이저 카메라의 합성 영상과, 그 영상에서 줄만 가려내는 작은 신경망(U-Net).

sensor.LaserLine 은 '단면 점이 잡음과 함께 나온다'고 가정한다. 여기서는 그 앞 단계, 카메라 영상에서 점을 읽는 일을 다룬다.
아크 빛·스패터·흄·반사가 섞이면 밝기만 보고 고르는 방법은 틀린 곳을 읽는다.

  Camera   레이저 평면의 점 (y, z) ↔ 화소 (줄, 열). 광 삼각법
  draw     단면 → 줄이 그어진 깨끗한 영상,  arc: 아크가 켜진 동안의 잡음
  Reader   신경망으로 읽기,  ridges: 신경망 없이 읽기 (견줄 기준)
  Eye      위를 묶어 SeamTracker 에 LaserLine 대신 끼우는 센서. 읽은 값이 토치를 움직인다

    ~/isaacsim62_env/bin/python -m weldsim.stripe --train      # GPU 가 있으면 GPU 로. assets/stripe/net-v1.pt
    ~/isaacsim62_env/bin/python -m weldsim.stripe --eval       # logs/stripe/eval.jsonl, renders/stills/stripe_reader.png

신경망이 읽은 값으로 토치를 옮겨도 된다 (2026-12-13 사람 승인, DECISIONS.md). 기본값은 LaserLine 이고, 켤 때만 Eye 를 쓴다.
신경망은 화소가 줄인지만 가린다. 홈 위치는 find_groove 가 정하고, 튄 값 버리기와 놓치면 멈추기는 SeamTracker 가 그대로 한다.
아크 잡음은 모양만 흉내 낸 합성이다. 실제 아크를 찍어 맞춘 값이 아니므로 실물에서의 성능은 알 수 없다.
잡음 만들기와 신경망 구조는 화낙로봇/stripe.py(필릿용)에서 가져와 V홈과 이 센서 배치에 맞췄다.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .groove import VGroove
from .seam import Seam
from .sensor import GrooveWorld, LaserLine, find_groove, stretch

ROOT = Path(__file__).resolve().parents[1]
NET = ROOT / "assets" / "stripe" / "net-v1.pt"
GROOVE = VGroove(12.0, 60.0)            # config/wps 의 맞대기 이음
ROWS, COLS = 256, 128                  # 영상: 줄 = 홈을 가로지르는 방향 y, 열 = 높이 방향 z


class Camera:
    """레이저 투광기에서 진행 방향으로 BASE 떨어져 비스듬히 보는 카메라. 단위 mm, 화소 (가정값)."""
    BASE, AIM = 60.0, 100.0            # 투광기와의 거리, 시선이 레이저 평면과 만나는 깊이 (= LaserLine.height_m)
    F = 466.0                          # 초점거리 [화소]: 높이 1 mm 에 약 2.1 열, 옆 1 mm 에 4 줄

    @classmethod
    def pixel(cls, y, z, x=0.0):
        """센서 좌표 (x, y, z) → (줄, 열)."""
        d = np.hypot(cls.BASE, cls.AIM)
        rx = np.asarray(x, float) - cls.BASE
        depth = (-cls.BASE * rx + cls.AIM * z) / d
        return cls.F * y / depth + ROWS / 2, cls.F * (cls.AIM * rx + cls.BASE * z) / d / depth + COLS / 2

    @classmethod
    def point(cls, row, col):
        """화소 → 레이저 평면 위의 점 (N,2) [mm]."""
        u, v = np.asarray(col) - COLS / 2, np.asarray(row) - ROWS / 2
        b, a = cls.BASE, cls.AIM
        z = (u * b * b + cls.F * b * a) / (cls.F * b - u * a)
        return np.column_stack([v * (b * b + z * a) / np.hypot(b, a) / cls.F, z])


ARC_ROW, ARC_COL = (float(x) for x in Camera.pixel(0.0, 100.0, -1000 * LaserLine.lookahead_m))     # 아크는 영상 왼쪽 밖에 있다


# --------------------------------------------------------------------------- 합성 영상
def stripe_columns(world, sensor_world: np.ndarray) -> np.ndarray:
    """줄마다 레이저 줄이 지나는 열 (못 본 줄은 nan)."""
    ideal = LaserLine(rays=1600, noise_mm=0.0, dropout=0.0, outlier=0.0)
    y, z = ideal.read(world, sensor_world).T
    row, col = Camera.pixel(y, z)
    order = np.argsort(row)
    out = np.interp(np.arange(ROWS) + 0.5, row[order], col[order], left=np.nan, right=np.nan)
    return np.where((out > 0) & (out < COLS), out, np.nan)


def draw(cols: np.ndarray, rng) -> np.ndarray:
    """줄이 그어진 영상 (밝기 0~1). 굵기는 장마다, 밝기는 줄을 따라 조금씩 다르다."""
    bright = np.interp(np.arange(ROWS), np.linspace(0, ROWS, 7), rng.uniform(0.55, 1.0, 7))
    image = bright[:, None] * np.exp(-((np.arange(COLS) + 0.5 - np.nan_to_num(cols, nan=-99.0)[:, None]) ** 2) / (2 * rng.uniform(1.0, 1.8) ** 2))
    return (image + rng.normal(0, 0.01, image.shape)).clip(0, 1).astype(np.float32)


def arc(image: np.ndarray, rng, level: float = 1.0) -> np.ndarray:
    """아크가 켜진 동안의 영상. level = 잡음 세기 (1 이 기본)."""
    import cv2
    h, w = image.shape
    rows, cols = np.mgrid[:h, :w].astype(np.float32)
    spot = np.array((ARC_ROW, ARC_COL)) + rng.normal(0, 4, 2)
    fume = cv2.GaussianBlur(rng.random((h, w)).astype(np.float32), (0, 0), 16)                      # 흄: 줄을 가리고 빛을 퍼뜨린다
    fume = (fume - fume.min()) / (np.ptp(fume) + 1e-9) * rng.uniform(0.0, 0.6) * level
    out = image * (1 - fume.clip(0, 1)) + 0.5 * fume
    out += level * rng.uniform(0.5, 2.5) / (1 + (np.hypot(rows - spot[0], cols - spot[1]) / rng.uniform(30, 70)) ** 2)      # 아크 빛
    sparks = np.zeros((h, w), np.float32)                                                          # 스패터가 노출 동안 그은 줄
    for _ in range(rng.poisson(8 * level)):
        angle, far, long = rng.uniform(-1.3, 1.3), rng.uniform(40, 240), rng.uniform(4, 45)
        a = spot + far * np.array((np.sin(angle), np.cos(angle)))
        b = a + long * np.array((np.sin(angle + rng.normal(0, 0.3)), np.cos(angle + rng.normal(0, 0.3))))
        cv2.line(sparks, (round(a[1]), round(a[0])), (round(b[1]), round(b[0])), float(rng.uniform(0.4, 1.2)), int(rng.integers(1, 3)))
    out += cv2.GaussianBlur(sparks, (0, 0), 0.7)
    if rng.random() < 0.5 * level:                                                                 # 반사: 줄이 맞은편 경사면에 비쳐 하나 더 보인다
        top = int(rng.integers(0, h - 40))
        band = slice(top, top + int(rng.integers(30, 90)))
        out[band] += rng.uniform(0.2, 0.6) * np.roll(image[band], int(rng.choice((-1, 1)) * rng.integers(5, 22)), axis=1)
    return (out + rng.normal(0, 0.03, out.shape)).clip(0, 1).astype(np.float32)


# --------------------------------------------------------------------------- 읽기
def centers(weight: np.ndarray, floor: float) -> np.ndarray:
    """줄마다 가장 센 화소 둘레(±4열)의 무게중심 열. 근거가 약한 줄은 nan."""
    c = np.arange(COLS)
    w = np.where((weight > floor) & (np.abs(c - weight.argmax(1)[:, None]) <= 4), weight, 0.0)
    total = w.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total > 3 * floor, (w * (c + 0.5)).sum(1) / total, np.nan)


def ridges(image: np.ndarray) -> np.ndarray:
    """신경망 없이: 번진 배경을 걷어 내고 남은 가는 세로줄 가운데 가장 뚜렷한 곳. 이웃 줄들과 동떨어진 것은 버린다."""
    import cv2
    fine = cv2.GaussianBlur(image, (0, 0), sigmaX=1.2, sigmaY=2.0) - cv2.GaussianBlur(image, (0, 0), sigmaX=5.0, sigmaY=2.0)
    c = centers(fine, 0.06)
    near = np.array([np.nanmedian(c[max(i - 6, 0):i + 7]) if np.isfinite(c[max(i - 6, 0):i + 7]).any() else np.nan for i in range(ROWS)])
    return np.where(np.abs(c - near) < 5, c, np.nan)


def points(cols: np.ndarray) -> np.ndarray:
    """읽은 열 → 단면 점 (M,2) [mm]. LaserLine.read 와 같은 꼴."""
    seen = np.isfinite(cols)
    return Camera.point(np.arange(ROWS)[seen] + 0.5, cols[seen])


def _net(wide: int = 12, out: int = 1):
    """세 번 줄였다가 되키우며 건너 잇는 U-Net. 영상 → 화소마다 줄일 로짓. 가중치 27만 개."""
    import torch
    from torch import nn
    pool, grow = nn.functional.max_pool2d, nn.functional.interpolate

    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.ReLU(), nn.Conv2d(o, o, 3, padding=1), nn.ReLU())

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.down = nn.ModuleList(block(i, o) for i, o in ((1, wide), (wide, 2 * wide), (2 * wide, 4 * wide), (4 * wide, 8 * wide)))
            self.up = nn.ModuleList(block(i, o) for i, o in ((12 * wide, 4 * wide), (6 * wide, 2 * wide), (3 * wide, wide)))
            self.out = nn.Conv2d(wide, out, 1)

        def forward(self, x):
            kept = []
            for k, layer in enumerate(self.down):
                x = layer(pool(x, 2) if k else x)
                kept.append(x)
            for layer, skip in zip(self.up, kept[-2::-1]):
                x = layer(torch.cat((grow(x, scale_factor=2), skip), 1))
            return self.out(x)
    return Net()


class Reader:
    def __init__(self, path: str | Path = NET):
        import torch
        self.torch, self.net = torch, _net()
        self.net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.net.eval()

    def __call__(self, image: np.ndarray) -> np.ndarray:
        with self.torch.no_grad():
            self.mask = self.torch.sigmoid(self.net(self.torch.from_numpy(image)[None, None]))[0, 0].numpy()      # 화소별 확률 (화면 표시용)
        return centers(self.mask, 0.5)


class Eye(LaserLine):
    """SeamTracker 에 끼우는 센서: 아크가 켜져 있는 동안 세기 level 의 잡음이 낀 카메라 영상에서 줄을 읽는다.

    아크가 꺼져 있으면 LaserLine 그대로다. 홈을 찾을 때는 판에서 180 mm 떨어져 이 카메라의 시야(약 100 mm) 밖이다.
    실물에는 멀리 보는 방법이 따로 있어야 한다. 아크가 켜졌는지는 실행기의 on_frame 에 붙인 watch 가 안다."""

    def __init__(self, level: float, reader=None, rng=None):
        super().__init__(rng=rng or np.random.default_rng(0))
        self.level, self.reader, self.arc_on = level, reader or Reader(), False

    def watch(self, t, q, base, arc_point, arc_pass):
        self.arc_on = arc_pass >= 0

    def read(self, world, sensor_world: np.ndarray) -> np.ndarray:
        if not self.arc_on:
            return super().read(world, sensor_world)
        return points(self.reader(arc(draw(stripe_columns(world, sensor_world), self.rng), self.rng, self.level)))

    def info(self) -> dict:
        return {"eye": "ridges" if self.reader is ridges else NET.stem, "arc_level": self.level}


# --------------------------------------------------------------------------- 문제 만들기
def scene(rng, groove: VGroove = GROOVE):
    """센서가 본 홈 하나를 흩어 놓는다. 반환: (world, 센서 자세, 홈 윗면 중심의 참값 (y, z) [mm], 비스듬히 봐서 늘어난 배율)."""
    world = GrooveWorld(Seam(np.array([[-0.5, 0, 0], [0.5, 0, 0]]), np.array([0, 0, 1.0])), groove)
    world.level_mm = rng.choice([0.0, rng.uniform(0, 0.7) * groove.depth_mm])                      # 앞 패스가 채운 높이
    # 자세 범위는 여섯 조합의 오프라인 용접에서 잰 것을 덮는다: 방향각 -29~10도, 앞뒤·옆 기움 각 10도, 높이 94~102 mm
    a, b, c = np.radians([rng.uniform(-14, 14), rng.uniform(4, 14) * rng.choice((-1, 1)), rng.uniform(-32, 32)])          # 옆 기움, 앞뒤 기움, 방향
    rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    S = np.eye(4)
    S[:3, :3] = rz @ ry @ rx @ np.diag([1.0, -1.0, -1.0])                                           # 센서 z = 모재 쪽
    top = np.array([0, 0, groove.depth_mm / 1000])
    side = 1000 * LaserLine.lookahead_m * np.sin(c) + rng.uniform(-8, 8)                           # 토치를 축 둘레로 돌린 만큼 앞을 보는 레이저가 옆으로 간다
    S[:3, 3] = top - S[:3, :3] @ np.array([0, side, 100 + rng.uniform(-7, 7)]) / 1000
    t = -(S[:3, 0] @ (top - S[:3, 3])) / S[0, 0]                                                   # 홈 윗면 중심선(월드 x축 방향)이 레이저 평면과 만나는 곳
    return world, S, ((top + [t, 0, 0] - S[:3, 3]) @ S[:3, 1:3]) * 1000, stretch(S[:3, 0], np.array([0, 0, 1.0]), np.array([0, 1.0, 0]))


def sample(rng, level: float | None = None):
    """(영상, 줄인 화소 표시, 홈 윗면 중심의 참값, 폭 배율)."""
    world, S, center, wide = scene(rng)
    cols = stripe_columns(world, S)
    if rng.random() < 0.3:                                                                         # 줄이 끊긴 데
        top = int(rng.integers(0, ROWS))
        cols[top:top + int(rng.integers(5, 40))] = np.nan
    image = arc(draw(cols, rng), rng, max(0.0, rng.uniform(-0.3, 3.2)) if level is None else level)
    return image, (np.abs(np.arange(COLS) + 0.5 - np.nan_to_num(cols, nan=-99.0)[:, None]) < 1.5).astype(np.float32), center, wide


def train(steps: int = 6000, batch: int = 16, seed: int = 0):
    import torch
    rng, dev = np.random.default_rng(seed), "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    net = _net().to(dev)
    opt = torch.optim.Adam(net.parameters(), 2e-3)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(4.0, device=dev))                 # 줄인 화소는 2 % 뿐이다
    for k in range(steps):
        x, y, *_ = zip(*(sample(rng) for _ in range(batch)))
        loss = loss_fn(net(torch.from_numpy(np.stack(x))[:, None].to(dev)), torch.from_numpy(np.stack(y))[:, None].to(dev))
        opt.zero_grad(); loss.backward(); opt.step(); plan.step()
        if k % 500 == 0 or k == steps - 1:
            print(f"{k}/{steps} 손실 {loss.item():.4f}", flush=True)
    NET.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in net.state_dict().items()}, NET)
    print("저장:", NET)


def evaluate(n: int = 400, seed: int = 10_000):
    """배울 때와 다른 난수로 만든 같은 영상을 두 방법으로 읽고, 똑같은 find_groove 로 홈 중심을 구해 참값과 견준다."""
    readers, log = {"고전": ridges, "신경망": Reader()}, ROOT / "logs" / "stripe" / "eval.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as f:
        for level in (0.0, 1.0, 2.0, 3.0):
            err = {k: [] for k in readers}
            for i in range(n):
                image, _, center, wide = sample(np.random.default_rng(seed + i), level)
                for k, read in readers.items():
                    c = find_groove(points(read(image)), GROOVE, np.random.default_rng(i), wide)
                    err[k].append([np.nan, np.nan] if c is None else c[:2] - center)
            for k, e in err.items():
                e = np.array(e)
                side, ok = np.abs(e[:, 0]), np.isfinite(e[:, 0])
                row = {"reader": k, "arc_level": level, "n": n, "found": int(ok.sum()), "side_rms_mm": round(float(np.sqrt(np.mean(e[ok, 0] ** 2))), 3),
                       "side_p95_mm": round(float(np.percentile(side[ok], 95)), 3), "height_rms_mm": round(float(np.sqrt(np.mean(e[ok, 1] ** 2))), 3),
                       "wrong_over_1mm": int((side[ok] > 1.0).sum())}                              # 찾았다고 했지만 1 mm 넘게 틀림: 가장 위험하다
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(json.dumps(row, ensure_ascii=False), flush=True)


def picture(seeds=(10_003, 10_007, 10_011), levels=(1.0, 2.0, 3.0), zoom: int = 4):
    """같은 영상을 두 방법이 어떻게 읽었나. 위부터 카메라 영상, 고전, 신경망. 초록 점 = 읽은 줄, 붉은 가로줄 = 홈 중심의 참값, 흰 가로줄 = 읽은 홈 중심."""
    import cv2
    net, blocks = Reader(), []
    for seed, level in zip(seeds, levels):
        image, _, center, wide = sample(np.random.default_rng(seed), level)
        base = cv2.resize(cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR), None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)
        shown = [base.copy()]
        for read in (ridges, net):
            cols, im = read(image), base // 2
            for r in np.flatnonzero(np.isfinite(cols)):
                cv2.circle(im, (round(cols[r] * zoom), round((r + 0.5) * zoom)), 2, (90, 230, 90), -1)
            c = find_groove(points(cols), GROOVE, np.random.default_rng(0), wide)
            for yz, color in ((center, (70, 70, 255)), (None if c is None else c[:2], (255, 255, 255))):
                if yz is not None:
                    y = round(float(Camera.pixel(*yz)[0]) * zoom)
                    cv2.line(im, (0, y), (im.shape[1], y), color, 1)
            shown.append(im)
        blocks.append(np.vstack([cv2.rotate(x, cv2.ROTATE_90_COUNTERCLOCKWISE) for x in shown]))
    out = ROOT / "renders" / "stills" / "stripe_reader.png"
    cv2.imwrite(str(out), np.hstack(blocks))
    print("저장:", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--eval", action="store_true")
    a = ap.parse_args()
    if a.train:
        train()
    if a.eval:
        evaluate()
        picture()
