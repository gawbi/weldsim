"""용접 흄 흡입 장치를 그린다: 토치를 감싼 흡입 부트, 팔에 걸린 주름 호스, 빨려 가는 연기.

모양은 로봇 토치용 흡입 키트(ABICOR BINZEL xFUME ROBO)와 휴대형 집진기(FES-200, isaac/amr.py)를 본떴다. 상표는 넣지 않는다.
연기는 패스 트레이싱(shots.py --spp 64)으로만 제대로 나온다: 실시간 렌더는 연기 뒤의 면을 연기가 있는 자리의 그늘로 칠한다.
보기용이다: 무게는 공구 3 kg 가정에 들어 있다고 보고(키트 무게는 공개 자료에 없다), 포집 성능은 계산하지 않는다 (fume.py).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..bases.amr import BOXES, EXTRACTOR_AT
from ..clearance import ArmBody
from ..executor import GRIND
from ..fume import Hose, Plume, tube
from ..robot import URDF, load_chain
from .amr import INLET
from .scene import _xform_from_matrix, add_triangles, bind, pbr_material

ROOT = Path(__file__).resolve().parents[2]
MOUTH = np.array([0.0, 0.0, -0.052])                  # 흡입구 (토치 TCP 좌표, z = 모재 쪽). 가스 노즐 끝 바로 뒤
OUTLET = np.array([0.0, 0.052, -0.205]), np.array([0.0, 0.5, -0.866])         # 부트에서 호스가 나가는 자리와 방향 (반대쪽은 그라인더가 오르내린다)
CLIP = np.array([0.0, 0.085, 0.085])                  # 팔꿈치(link3) 바깥쪽의 호스 고리
HOSE_M = (1.0, 0.8)                                   # 집진기~팔꿈치, 팔꿈치~토치
NITS = np.pi * 1133.6                                 # UsdPreviewSurface 의 발광 값 1 에 해당하는 OmniPBR 발광 세기
CELLS, LIGHTS = 8, 7                                  # 연기 그림의 칸: 세로 = 밝기 7단계 × 짙기 8단계, 가로 = 무늬 4가지


def lathe(profile, sides: int = 40) -> np.ndarray:
    """(z, 반지름) 윤곽을 z축 둘레로 돌린 삼각형들."""
    a = np.linspace(0, 2 * np.pi, sides + 1)
    z, r = np.array(profile, float).T
    P = np.stack([np.outer(r, np.cos(a)), np.outer(r, np.sin(a)), np.repeat(z[:, None], sides + 1, 1)], axis=2)
    a, b, c, d = P[:-1, :-1], P[1:, :-1], P[1:, 1:], P[:-1, 1:]
    return np.concatenate([np.stack([a, b, c], 2), np.stack([a, c, d], 2)]).reshape(-1, 3, 3)


def _along(p, d) -> np.ndarray:
    """원점이 p, z축이 d 인 자세."""
    z = np.asarray(d, float) / np.linalg.norm(d)
    x = np.cross([0.0, 1.0, 0.0] if abs(z[1]) < 0.9 else [0.0, 0.0, 1.0], z)
    T = np.eye(4)
    T[:3, 0], T[:3, 2], T[:3, 3] = x / np.linalg.norm(x), z, p
    T[:3, 1] = np.cross(z, T[:3, 0])
    return T


def _puffs(path: Path, colors: np.ndarray, px: int = 96) -> tuple[str, str]:
    """연기 덩이 그림 두 장: 색(밝기 단계마다 한 줄)과 투명도. 가운데가 짙고 가장자리는 울퉁불퉁하게 풀어진다."""
    import cv2
    rng, y = np.random.default_rng(0), (np.arange(px) + 0.5) / px * 2 - 1
    r = np.hypot(*np.meshgrid(y, y))
    hue, alpha = np.zeros((LIGHTS * CELLS * px, 4 * px, 3)), np.zeros((LIGHTS * CELLS * px, 4 * px))
    for j in range(4):
        n = sum(cv2.GaussianBlur(rng.normal(size=(px, px)), (0, 0), s * px / 128) * s * px / 128 * w for s, w in ((5, 1.0), (10, 1.2), (20, 1.0)))
        soft = np.clip(1.0 - r * (1 + 0.22 * n), 0, 1) ** 2.2 * np.clip((0.97 - r) / 0.3, 0, 1)
        for i in range(LIGHTS * CELLS):
            at = slice(i * px, (i + 1) * px), slice(j * px, (j + 1) * px)
            alpha[at] = soft * ((i % CELLS + 0.5) / CELLS) ** 1.6 * 0.45
            hue[at] = (colors[i // CELLS] / colors.max())[::-1]
    path.parent.mkdir(parents=True, exist_ok=True)
    files = str(path) + "_color.png", str(path) + "_alpha.png"
    for f, img in zip(files, (hue, alpha)):
        cv2.imwrite(f, np.round(255 * img).astype(np.uint8))
    return files


class Extraction:
    def __init__(self, stage, arm_root: str, root: str = "/World/fume", glow=(0.55, 0.62, 0.70), arc_glow: float = 2.0, sucks: bool = True):
        """glow: 하늘빛·작업등을 받은 연기의 밝기, arc_glow: 아크 바로 옆에서 더 밝아지는 만큼 (렌더 밝기에 맞춘 보기용 값). sucks=False: 흡입을 끈 모습."""
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt
        self.chain, self.body = load_chain(), ArmBody(load_chain(), URDF, 400)
        self.glow, self.arc_glow, self.sucks = np.array(glow, float), arc_glow, sucks
        self.hose, self.plume, self._t = Hose(*HOSE_M), Plume(), None
        UsdGeom.Xform.Define(stage, root)
        rubber = pbr_material(stage, f"{root}/rubber", (0.020, 0.021, 0.023), 0.0, 0.55)
        steel = pbr_material(stage, f"{root}/steel", (0.5, 0.5, 0.52), 0.9, 0.3)
        tcp = next(p for p in Usd.PrimRange(stage.GetPrimAtPath(arm_root)) if p.GetName() == "torch_tcp").GetPath()
        boot = UsdGeom.Xform.Define(stage, tcp.AppendChild("fume_boot")).GetPath()
        z = MOUTH[2]
        add_triangles(stage, f"{boot}/cone", lathe([(z - 0.020, 0.0125), (z, 0.0185), (z, 0.0205), (z - 0.050, 0.0235), (z - 0.095, 0.0280), (z - 0.150, 0.0285), (z - 0.158, 0.0235)]), rubber)
        for i, (at, r) in enumerate(((z - 0.092, 0.0288), (z - 0.145, 0.0292))):
            add_triangles(stage, f"{boot}/band{i}", lathe([(at - 0.004, r - 0.002), (at - 0.004, r), (at + 0.004, r), (at + 0.004, r - 0.002)]), steel)
        T = _along(OUTLET[0], OUTLET[1])
        add_triangles(stage, f"{boot}/neck", lathe([(-0.060, 0.0175), (-0.004, 0.0175), (-0.004, 0.0215), (0.030, 0.0215), (0.030, 0.0150)]) @ T[:3, :3].T + T[:3, 3], rubber)
        n, sides = tube(np.cumsum(np.full((self.hose.n, 3), 0.01), axis=0), self.hose.R).shape[:2]
        ring = np.arange(sides)
        a = (np.arange(n - 1)[:, None] * sides + ring).reshape(-1)
        b = (np.arange(n - 1)[:, None] * sides + (ring + 1) % sides).reshape(-1)
        self.tube = UsdGeom.Mesh.Define(stage, f"{root}/hose")
        self.tube.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.column_stack([a, b, b + sides, a + sides]).astype(np.int32).reshape(-1)))
        self.tube.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(a), 4, np.int32)))
        self.tube.CreateSubdivisionSchemeAttr("none"); self.tube.CreateDoubleSidedAttr(True)
        bind(self.tube.GetPrim(), rubber)
        self.loop = add_triangles(stage, f"{root}/loop", lathe([(-0.012, 0.0195), (-0.012, 0.0225), (0.012, 0.0225), (0.012, 0.0195)]), steel)

        k = np.linspace(0, 1, LIGHTS)[:, None]
        self.colors = self.glow * (self.arc_glow * np.array([0.72, 0.84, 1.0]) / self.glow) ** k             # 멀리 있는 연기 → 아크 바로 옆
        hue, alpha = _puffs(ROOT / "assets" / "usd" / "fume", self.colors)
        m = UsdShade.Material.Define(stage, f"{root}/smoke")
        s = UsdShade.Shader.Define(stage, f"{root}/smoke/pbr")               # UsdPreviewSurface 의 투명도는 유리처럼 비칠 뿐이라 연기가 안 된다
        s.SetSourceAsset("OmniPBR.mdl", "mdl"); s.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
        V = Sdf.ValueTypeNames
        for name, kind, value in (("diffuse_color_constant", V.Color3f, Gf.Vec3f(0, 0, 0)), ("reflection_roughness_constant", V.Float, 1.0), ("specular_level", V.Float, 0.0),
                                  ("enable_emission", V.Bool, True), ("emissive_color", V.Color3f, Gf.Vec3f(1, 1, 1)), ("emissive_intensity", V.Float, float(self.colors.max()) * NITS),
                                  ("enable_opacity", V.Bool, True), ("enable_opacity_texture", V.Bool, True)):
            s.CreateInput(name, kind).Set(value)
        for name, f in (("emissive_color_texture", hue), ("opacity_texture", alpha)):
            i = s.CreateInput(name, V.Asset)
            i.Set(Sdf.AssetPath(f)); i.GetAttr().SetColorSpace("raw")
        m.CreateSurfaceOutput("mdl").ConnectToSource(s.ConnectableAPI(), "out")
        self.smoke = UsdGeom.Mesh.Define(stage, f"{root}/puffs")
        self.smoke.CreateSubdivisionSchemeAttr("none"); self.smoke.CreateDoubleSidedAttr(True)
        self.st = UsdGeom.PrimvarsAPI(self.smoke).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        bind(self.smoke.GetPrim(), m)
        import carb
        for k in ("raytracing", "pathtracing"):
            carb.settings.get_settings().set(f"/rtx/{k}/fractionalCutoutOpacity", True)

    def update(self, t: float, q, arm: np.ndarray, arc, arc_pass: int):
        """실행기 on_frame 과 같은 값으로 연기를 흘린다. 갈아낼 때는 쇳가루가 나온다."""
        dt = 1 / 60 if self._t is None else t - self._t
        self._t = t
        if not 0 < dt < 0.5:
            return
        tool = arm @ self.chain.fk(q)
        mouth = tool[:3, 3] + tool[:3, :3] @ MOUTH if self.sucks else None
        source = np.asarray(arc) if arc_pass >= 0 or arc_pass == GRIND else None
        self.plume.step(dt, source, mouth, 1.0 if arc_pass >= 0 else 0.35)
        self._lit = arc_pass >= 0
        self._arc = np.asarray(arc, float)

    def draw(self, q, arm: np.ndarray, body: np.ndarray, eye: np.ndarray):
        """호스를 늘어뜨리고, 연기 덩이를 카메라(eye) 쪽으로 세워 그린다."""
        from pxr import Vt
        T, at = arm.copy(), {}
        for name, local in self.chain.link_locals(q):
            T = T @ local
            at[name] = T.copy()
        tool, elbow = at["torch_tcp"], at["link3"]
        boxes = [(body @ _along(c, [0, 0, 1.0]), np.array(h)) for c, h in BOXES]
        clip = elbow[:3, 3] + elbow[:3, :3] @ CLIP
        line = self.hose.settle((body[:3, 3] + body[:3, :3] @ (np.add(INLET, EXTRACTOR_AT)), body[:3, 0]), clip,
                                (tool[:3, 3] + tool[:3, :3] @ OUTLET[0], tool[:3, :3] @ OUTLET[1]), self.body.points(q) @ arm[:3, :3].T + arm[:3, 3], boxes)
        self.tube.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(tube(line, self.hose.R).reshape(-1, 3).astype(np.float32)))
        _xform_from_matrix(self.loop.GetPrim(), _along(clip, line[self.hose.k + 1] - line[self.hose.k - 1]))
        p, size, dens = self.plume.p, self.plume.size(), self.plume.density()
        show = dens > 0.02
        if not show.any():
            self.smoke.CreateVisibilityAttr().Set("invisible")
            return
        p, size, dens, look = p[show], size[show], dens[show], self.plume.look[show]
        z = eye - p
        far = np.linalg.norm(z, axis=1, keepdims=True)
        z /= far
        p, size = p + z * size[:, None], size * (1 - size / far[:, 0])       # 덩이 반지름만큼 앞으로 (보이는 크기는 그대로): 기둥이나 판에 닿은 연기가 직선으로 잘려 보이지 않게
        x = np.cross([0, 0, 1.0], z)
        x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)
        y = np.cross(z, x)
        corner = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float)
        P = p[:, None] + size[:, None, None] * (corner[None, :, :1] * x[:, None] + corner[None, :, 1:] * y[:, None])
        row = np.clip((dens ** (1 / 1.6) * CELLS).astype(int), 0, CELLS - 1)
        near = self._lit * np.minimum(1.0, (0.02 / np.maximum(np.linalg.norm(p - self._arc, axis=1), 1e-3)) ** 2)      # 아크 빛은 거리의 제곱으로 준다
        row += CELLS * np.round((LIGHTS - 1) * np.clip(1 + np.log(np.maximum(near, 1e-9)) / np.log(self.colors[-1].max() / self.colors[0].max()), 0, 1)).astype(int)
        uv = (np.stack([look, LIGHTS * CELLS - 1 - row], 1)[:, None] + (corner + 1) / 2 * 0.98 + 0.01) / [4, LIGHTS * CELLS]
        n = len(p)
        self.smoke.CreateVisibilityAttr().Set("inherited")
        self.smoke.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(P.reshape(-1, 3).astype(np.float32)))
        self.smoke.CreateFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(n, 4, np.int32)))
        self.smoke.CreateFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(np.arange(4 * n, dtype=np.int32)))
        self.st.Set(Vt.Vec2fArray.FromNumpy(uv.reshape(-1, 2).astype(np.float32)))
