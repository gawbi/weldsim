"""촬영 카메라와 mp4 녹화 (Replicator 렌더 프로덕트 → ffmpeg)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np


class FilmCamera:
    def __init__(self, stage, res=(1920, 1080), path: str = "/World/film_cam"):
        import omni.replicator.core as rep
        from pxr import Gf, UsdGeom
        self.res = tuple(res)
        self.cam = UsdGeom.Camera.Define(stage, path)
        self.cam.CreateHorizontalApertureAttr(36.0)                    # 풀프레임 센서
        self.cam.CreateVerticalApertureAttr(36.0 * res[1] / res[0])
        self.cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 10000.0))
        self._op = UsdGeom.Xformable(self.cam).AddTransformOp()
        self._rp = rep.create.render_product(path, self.res)
        self._rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        self._rgb.attach(self._rp)

    def look(self, eye, target, focal_mm: float = 50.0, fstop: float = 0.0, up=(0, 0, 1)):
        from pxr import Gf
        self.eye = eye = np.asarray(eye, float)
        target = np.asarray(target, float)
        self._op.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(*map(float, up))).GetInverse())
        self.cam.CreateFocalLengthAttr().Set(float(focal_mm))
        # USD 조리개는 장면 단위의 1/10 기준 → 미터 장면에서는 f값에 100 을 곱해야 실제 심도가 나온다
        self.cam.CreateFStopAttr().Set(float(fstop) * 100.0)
        self.cam.CreateFocusDistanceAttr().Set(float(np.linalg.norm(target - eye)))

    def project(self, points: np.ndarray) -> np.ndarray:
        """월드 점 (N,3) → 화면 좌표 (N,2) [px]. 카메라 뒤(또는 1 cm 안쪽)의 점은 nan: 그대로 나누면 화면 반대편으로 뒤집힌다."""
        V = np.array(self._op.Get()).T                                  # 카메라 → 월드 (USD 는 행 벡터)
        c = (np.asarray(points, float) - V[:3, 3]) @ V[:3, :3]
        c[c[:, 2] > -0.01] = np.nan
        f = self.cam.GetFocalLengthAttr().Get() / 36.0 * self.res[0]
        return np.column_stack([self.res[0] / 2 - f * c[:, 0] / c[:, 2], self.res[1] / 2 + f * c[:, 1] / c[:, 2]])

    def frame(self) -> np.ndarray | None:
        """마지막 렌더 (H,W,3 uint8). 첫 몇 프레임은 아직 비어 있을 수 있다."""
        a = np.asarray(self._rgb.get_data())
        return a[:, :, :3] if a.ndim == 3 and a.size else None

    def save_png(self, path: str | Path) -> None:
        from PIL import Image
        img = self.frame()
        if img is None:
            raise RuntimeError("렌더된 프레임이 아직 없음 — app.step 을 몇 번 더 돌린 뒤 저장")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(img).save(path)


class VideoWriter:
    def __init__(self, path: str | Path, res, fps: int = 30):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path, self.frames = Path(path), 0
        self._p = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{res[0]}x{res[1]}", "-r", str(fps), "-i", "-",
             "-threads", "8", "-c:v", "libx264", "-crf", "16", "-preset", "medium", "-pix_fmt", "yuv420p", str(path)],
            stdin=subprocess.PIPE)

    def add(self, img: np.ndarray):
        self._p.stdin.write(np.ascontiguousarray(img, np.uint8).tobytes())
        self.frames += 1

    def close(self):
        self._p.stdin.close()
        if self._p.wait() != 0:
            raise RuntimeError(f"ffmpeg 실패: {self.path}")
