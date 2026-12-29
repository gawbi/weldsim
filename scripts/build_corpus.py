"""에이전트가 찾아볼 문서 코퍼스(docs/corpus/*.md)를 프로젝트의 실제 값에서 만든다.

    python3 scripts/build_corpus.py

WPS 는 config/wps, PQR 은 조건 탐색 코드, 대상 목록은 현장 생성기, 검사 기준·작업 절차는 코드 상수, 검사 기록은 logs/ 에서 온다.
손으로 쓴 숫자가 없으므로 값이 바뀌면 다시 돌리면 된다. 빈 줄이 조각의 경계이고, 검색할 때 조각마다 제목이 붙는다.
사내 문서나 유료 규격 원문은 없다. 생기면 같은 폴더에 .md 로 넣는다.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from weldsim.bases import MagneticSpider, Quadruped, VacuumSpider, WheeledAMR  # noqa: E402
from weldsim.bases.vacuum import PAD_M  # noqa: E402
from weldsim.bases.spider_legs import CrawlGait  # noqa: E402
from weldsim import fill  # noqa: E402
from weldsim.bead import pass_levels  # noqa: E402
from weldsim.executor import BURR_M, GRIND_STEP_MM, LIFT_M, SCAN_M  # noqa: E402
from weldsim.inspection import DEFAULT_ACCEPTANCE  # noqa: E402
from weldsim.site.targets import BF_AREAS, KIND, SiteTargets, area_of, base_kind, base_metal, blocked  # noqa: E402
from weldsim.workflow import REPAIR_HALF_M, WeldWorkflow, WorkflowConfig  # noqa: E402
from weldsim.wps import load_wps  # noqa: E402

OUT = ROOT / "docs" / "corpus"
POS = {"1G": "아래보기(바닥)", "2G": "수평(벽의 가로 이음)", "3G": "수직(벽의 세로 이음)", "4G": "위보기(천장)", "5G": "배관 원주(고정 수평관)"}
ROBOT = {"spider": "자석발 스파이더", "amr": "바퀴형 AMR", "quadruped": "사족보행 로봇개", "vacuum": "진공발 스파이더"}
DEFECT = {"crack": "균열", "lack_of_fusion": "융합불량", "porosity": "기공", "undercut": "언더컷", "excess_reinforcement": "덧살 과다"}
TWI = "TWI Job Knowledge 100(Welding of ferritic cryogenic steels)"
NI9 = [f"9%Ni강 주의: 용가재는 니켈계(AWS ENiCrMo-3 계열)를 쓴다. 층간 온도 150 ℃ 이하는 {TWI}, 예열 10 ℃ 는 같은 글이 인용한 ASME B31.3 값이다.",
       "9%Ni강 전류·전압·용접 속도·입열량 범위의 출처: 공개 자료에서 찾지 못해 SM490 용 시뮬레이션 값을 그대로 둔 가정값이다. 실제 시공 전에 절차 인정 시험(PQR)으로 정해야 한다.",
       f"9%Ni강 잔류 자기: 약 50 가우스를 넘으면 아크가 쏠린다(아크 블로, TWI FAQ). 용접 전에 재고, 넘으면 탈자한다. 자석을 쓰는 로봇과 공구를 대지 않는다."]
NOTE = "시뮬레이션용 가상 문서다. 실제 시공에 쓰지 않는다."


def write(name: str, title: str, parts: list[str]):
    (OUT / name).write_text(f"# {title}\n\n" + "\n\n".join(p.strip() for p in parts) + "\n", encoding="utf-8")


def wps_doc(w):
    h, v = w.heat_input_kj_mm, w.weaving
    write(f"{w.wps_id}.md", f"{w.wps_id} 용접절차서 (모재 {w.base_metal}, 자세 {w.position} {POS[w.position]}, 두께 {w.thickness_mm:g} mm)", [
        f"적용 범위: 모재 {w.base_metal}, 두께 {w.thickness_mm:g} mm, 이음 형상 V홈 맞대기 60도({w.joint}), 자세 {w.position}. 용접법 {w.process}. {NOTE}",
        f"용접 조건: 전류 {w.current_a:g} A, 전압 {w.voltage_v:g} V, 용접 속도 {w.travel_speed_mm_s:g} mm/s, 와이어 송급 속도 {w.wire_feed_mm_s:g} mm/s, "
        f"와이어 지름 {w.wire_diameter_mm:g} mm.",
        f"루트 간격(틈): 허용 {w.root_gap_mm.lo:g}~{w.root_gap_mm.hi:g} mm. 패스 수 {w.passes}(틈 0 mm), 잰 틈에 따라 {w.pass_range.lo:g}~{w.pass_range.hi:g}.",
        f"입열량: 기준 조건에서 {w.heat_input():.2f} kJ/mm (아크 효율 {w.arc_efficiency:g}). 허용 범위 {h.lo:g}~{h.hi:g} kJ/mm. 벗어나면 이 절차서로 용접할 수 없다.",
        f"온도: 예열 온도 {w.preheat_c:g} ℃, 층간 온도 최대 {w.interpass_max_c:g} ℃.",
        f"토치 자세: 작업각 {w.work_angle_deg:g}도, 진행각 {w.travel_angle_deg:g}도, 팁-모재 거리(CTWD) {w.ctwd_mm:g} mm.",
        f"위빙: {v.pattern}, 진폭 {v.amplitude_mm:g} mm (홈이 비드보다 넓은 층에서는 {v.amplitude_max_mm:g} mm 까지 넓힌다), 주파수 {v.frequency_hz:g} Hz, 양 끝 정지 {v.dwell_s:g} 초.",
        f"경로 정밀도: 토치 경로 허용 오차 {w.path_tol_mm:g} mm (로봇 자격 시험의 합격선).",
        *(NI9 if w.base_metal == "9%Ni" else []),
    ])


def pqr_doc(w):
    wf = WeldWorkflow(w, None, WheeledAMR(), None)
    best = wf.run_pqr()
    rows = wf.rec.events[-1]["candidates"]
    ok = [r for r in rows if r["ok"]]
    pid = w.wps_id.replace("WPS", "PQR")
    write(f"{pid}.md", f"{pid} 절차 인정 기록 ({w.wps_id}, 모재 {w.base_metal}, 자세 {w.position})", [
        f"시험 방법: {w.wps_id} 기준 전류 ±20 A, 속도 0.8~1.2배의 {len(rows)}가지 조건을 입열량과 비드 단면 경험식으로 비교했다. 쿠폰을 실제로 용접한 시험이 아니다. {NOTE}",
        f"채택 조건: 전류 {best.current_a:g} A, 용접 속도 {best.travel_speed_mm_s:g} mm/s, 입열량 {best.heat_input():.2f} kJ/mm.",
        f"입열량 범위를 지킨 조건 {len(ok)}개:\n" + "\n".join(f"- {r['I']:g} A, {r['v']:g} mm/s: 입열량 {r['HI']} kJ/mm, 비드 폭 {r['w']} mm, 높이 {r['h']} mm" for r in ok),
        "범위를 벗어나 뺀 조건: " + (", ".join(f"{r['I']:g} A / {r['v']:g} mm/s" for r in rows if not r["ok"]) or "없음") + ".",
    ])
    return best


def targets_doc(wps):
    t = SiteTargets()
    groups = defaultdict(lambda: defaultdict(int))
    for s in t.site.seams:
        groups[area_of(s.name)][s.position] += 1
    part = {a: p for a, p, _ in BF_AREAS}
    example = {}
    for s in t.site.seams:
        example.setdefault((area_of(s.name), s.position), s.name)

    def cannot(a, p, n):
        """로봇이 설 수 없는 이음이 몇 곳이고 왜인지."""
        bad = [(s.name, why) for s in t.site.seams if area_of(s.name) == a and s.position == p and (why := blocked(s))]
        if not bad:
            return ""
        which = "모두" if len(bad) == n else f"이 중 {len(bad)}곳({', '.join(sorted({x.rsplit('_', 1)[0] + '_*' for x, _ in bad}))})은"
        return f". {which} 로봇 배치 불가, 사람이 용접해야 한다 ({bad[0][1]})"

    parts = [f"구역 나누기: 고로 본체는 아래에서 위로 {', '.join(f'{a}({p})' for a, p, _ in BF_AREAS)}이다. "
             "수직 이음은 같은 단의 강판과 강판 사이 세로 이음(3G), 수평 이음은 위아래 단 사이 원주 이음(2G)이다. " + NOTE]
    for a, by in groups.items():
        one = example[(a, next(iter(by)))]
        metal, have = base_metal(one), {w.position: w.wps_id for w in wps if w.base_metal == base_metal(one)}
        parts.append(f"{a}{f' ({part[a]})' if a in part else ''}: 모재 {metal}, 홈 깊이 12 mm, 맡는 로봇 {ROBOT[base_kind(one)]}.\n" + "\n".join(
            f"- {KIND[p]} {p}: {n}곳, 이음 번호 예 {example[(a, p)]}, 적용 WPS {have.get(p, '없음 (보유한 절차서가 없어 용접할 수 없다. 사람이 절차서를 마련해야 한다)')}{cannot(a, p, n)}"
            for p, n in by.items()))
    write("용접대상목록.md", "용접 대상 목록 (가상 제철소 건설현장)", parts)


def rules_docs(w, cfg):
    a = DEFAULT_ACCEPTANCE
    write("검사기준.md", "용접 검사 기준 (합격·불합격)", [
        f"균열(crack)과 융합불량(lack of fusion): 크기에 상관없이 허용하지 않는다. {NOTE}",
        f"기공(porosity): 하나의 크기 {a['porosity']:g} mm 이하, 개수는 용접 길이 1 m 에 4개 이하. 1미터에 4개까지는 되고, 넘으면 불합격이라 갈아내고 다시 용접한다.",
        f"언더컷(undercut): 깊이 {a['undercut']:g} mm 이하.",
        f"덧살(excess reinforcement): 높이 {a['excess_reinforcement']:g} mm 이하.",
        f"덜 채움(underfill): 판 윗면보다 낮은 깊이 {a['underfill']:g} mm 이하.",
        f"경로 오차: 용접선에서 벗어난 최대 거리가 {2 * w.path_tol_mm:g} mm 를 넘으면 불합격. 로봇 자격 시험은 평균 제곱근(RMS) {w.path_tol_mm:g} mm 이하.",
        "기준의 출처: 위 값은 시뮬레이션용 예시다. 실제 공사에서는 적용 규격의 품질 등급 표로 바꿔야 하며, 규격 원문은 이 문서함에 없다.",
    ])
    flat = fill.plan(w, [[0.0, 500.0], [0.0, 0.0]])
    lv = [pass_levels(flat, p) for p in range(flat.passes)]
    need = ", ".join(f"틈 {g} mm 는 {fill.plan(w, [[0.0, 500.0], [float(g)] * 2]).passes}패스" for g in range(0, int(w.root_gap_mm.hi) + 1, 2))
    write("작업절차.md", "로봇 용접 작업 절차", [
        f"순서: WPS 검증 → PQR 조건 탐색 → 로봇 자격 시험 → 베이스 이동 → 안착 확인 → 용접 → 검사 → 보수 → 기록. {NOTE}",
        "승인: 아크를 켜기 전과 보수를 시작하기 전에 매번 사람의 승인을 받는다. 승인이 없으면 시작하지 않는다.",
        f"보수: 검사에서 불합격한 결함 자리를 앞뒤 {REPAIR_HALF_M * 1000:g} mm 씩 홈 바닥까지 갈아내고 그 자리만 다시 용접한 뒤 다시 검사한다. "
        f"한 구간에 보수는 최대 {cfg.max_repairs}회. 그래도 불합격이면 사람이 판단한다.",
        f"그라인딩: 지름 {BURR_M * 2000:g} mm 회전 버로 한 번에 {GRIND_STEP_MM:g} mm 깊이씩 깎는다.",
        f"용접선 찾기: 아크를 켜기 전에 라인 레이저로 홈을 {SCAN_M * 1000:g} mm 훑어 실제 위치를 잰다. 홈을 찾지 못하면 아크를 켜지 않고 멈춰 사람에게 알린다. "
        f"접근 높이는 판 위 {LIFT_M * 1000:g} mm.",
        f"구간 나누기: 긴 용접선은 팔이 닿는 길이에 맞춰 최대 {cfg.max_segment_m * 1000:g} mm 구간으로 나누고, 구간마다 베이스를 옮긴다.",
        f"틈 재기: 아크를 켜기 전에 구간 전체를 레이저로 훑어 루트 간격을 {fill.STEP_MM:g} mm 마다 잰다. 잰 틈으로 패스 수와 자리마다의 용접 속도를 정하고, 그 계획을 승인 요청에 적는다. 전류·전압·송급은 바꾸지 않는다. "
        f"{w.wps_id} 기준 조건의 예: {need}. 마지막 패스 앞에서 채운 높이를 다시 재어 속도를 고치고, 모자라면 한 패스를 더한다.",
        "틈이 너무 넓을 때: 잰 틈이 WPS 의 허용 루트 간격을 넘거나 입열량 범위 안에서 채울 수 없으면 용접하지 않고 사람에게 알린다. 벌어진 홈의 바닥에는 세라믹 받침을 댄다(가정).",
        "다층 용접(틈 0 mm): " + ", ".join(f"{i + 1}패스는 홈 바닥에서 {lo:.1f}~{hi:.1f} mm 를 채운다" for i, (lo, hi) in enumerate(lv)) + ".",
        "대상 변경: 용접을 시작한 이음은 중간에 WPS 를 바꾸지 않는다.",
    ])
    sp, dog, amr, vac = MagneticSpider(), Quadruped(), WheeledAMR(), VacuumSpider()
    write("로봇배치.md", "로봇과 이동 베이스 배치 기준", [
        f"용접 팔: 뉴로메카 OPTi3 한 종류. 무게 10.9 kg, 가반하중 3 kg, 카탈로그 도달 거리 940 mm. 토치·센서·그라인더를 합친 공구 질량은 {sp.tool_mass_kg:g} kg 으로 가정. {NOTE}",
        f"자석발 스파이더: 벽·철피·천장처럼 서 있을 수 없는 강판 면의 이음(2G, 3G, 4G). 발 하나의 흡착력 {sp.magnet_force_n:g} N, 마찰계수 {sp.friction:g}, 안전율 {sp.safety_factor:g} 로 떨어짐과 미끄러짐을 확인한다.",
        f"자석발을 쓸 수 있는 표면: 숍 프라이머 {sp.coat_m * 1e6:g} µm 까지(가정값). 자석은 강판과의 틈에 민감해서 1 mm 뜨면 흡착력이 {100 * sp.hold(1e-3) / sp.hold(0.0):.0f} % 로 떨어진다. 그래서 정격 {sp.rated_n:g} N 자석을 쓰고, 두꺼운 도장·녹·스패터가 있는 자리는 먼저 걷어낸다.",
        f"자석발의 걷는 순서: 한 번에 한 발만 떼고, 디딘 발의 흡착력이 {sp.magnet_force_n:g} N 을 넘는 것을 확인한 뒤에만 다음 발을 뗀다. 약하게 붙으면 {CrawlGait.RETRY * 1000:g} mm 옮겨 다시 딛고, 네 자리 모두 약하면 멈춘다.",
        f"사족보행 로봇개: 계단을 올라가야 하는 파이프랙 통로 바닥 이음(1G). 가반하중 {dog.payload_kg:g} kg. 용접할 때는 걷기를 멈추고 몸통을 낮춰 고정한다.",
        f"바퀴형 AMR: 공장동 데크처럼 평평한 바닥 이음(1G). 가반하중 {amr.payload_kg:g} kg, 최고 속도 {amr.max_speed:g} m/s. 계단은 오르지 못한다.",
        f"진공발 스파이더: 9%Ni강 연료탱크의 벽 이음(2G, 3G). 자석을 쓰지 않고 발 네 개의 진공 패드로 붙어 스스로 걷는다. 패드 지름 {PAD_M * 2000:g} mm, 하나의 흡착력 {vac.magnet_force_n:.0f} N, 마찰계수 {vac.friction:g}, 안전율 {vac.safety_factor:g} (가정값).",
        f"진공발의 걷는 순서: 한 번에 한 발만 떼고, 진공이 찬 것을 확인한 뒤에만 다음 발을 뗀다. {CrawlGait.SEAL_S:g}초 안에 진공이 안 차면 {CrawlGait.RETRY * 1000:g} mm 옮겨 다시 딛고, 네 자리 모두 안 차면 멈춘다.",
        f"자석과 9%Ni강: 9%Ni강은 자석이 닿으면 쉽고 강하게 자화돼 아크가 쏠리고(아크 블로), 심하면 아크 용접을 할 수 없다({TWI}). 그래서 자석발 스파이더를 쓰지 않고 진공발 스파이더를 쓴다.",
    ])


def inspection_doc():
    parts = [f"이 기록은 시뮬레이션 실행 기록(jsonl)을 그대로 요약한 것이다. {NOTE}"]
    s = ROOT / "logs" / "sites" / "summary.json"
    if s.is_file():
        d = json.loads(s.read_text(encoding="utf-8"))
        parts.append(f"무작위 현장 일괄 시험 (BIM 오차 ±50 mm, ±1도): {d['n']}곳 중 {d['passed']}곳 합격. 출처 logs/sites/summary.json")
        for k, g in d["groups"].items():
            b, pos = k.split("/")
            rows = [r for r in d["rows"] if r["base"] == b and r["position"] == pos]
            parts.append(f"무작위 현장 일괄 시험, {ROBOT[b]} {pos}: {g['n']}곳 중 {g['passed']}곳 합격, 경로 RMS 중앙값 {g['rms_mm_median']} mm, 보수 {sum(r['repairs'] for r in rows)}회.")
    for p in sorted((ROOT / "logs" / "runs").glob("*.jsonl")):
        ev = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
        rec = [e for e in ev if e["step"] == "RECORD"]
        if rec and not p.name.startswith("agent"):
            reasons = [r for e in ev if e["step"] == "INSPECT" and not e["passed"] for r in e["reasons"]]
            rms = [e["rms_mm"] for e in ev if e["step"] in ("INSPECT", "REPAIR")]
            parts.append(f"물리 시뮬레이션 실행 {p.stem}: 구간 {len(rec)}개, 합격 {sum(e['final_pass'] for e in rec)}개, 보수 {sum(e['repairs'] for e in rec)}회, "
                         f"경로 RMS 최대 {max(rms):.2f} mm. 첫 검사 불합격 사유: {'; '.join(reasons) or '없음'}.")
    write("검사기록.md", "용접 검사 기록", parts)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    wps = [load_wps(p) for p in sorted((ROOT / "config" / "wps").glob("*.json"))]
    for w in wps:
        wps_doc(w)
        pqr_doc(w)
    targets_doc(wps)
    rules_docs(wps[0], WorkflowConfig())
    inspection_doc()
    for p in sorted(OUT.glob("*.md")):
        print(p.name, len(p.read_text(encoding="utf-8")), "자")


if __name__ == "__main__":
    main()
