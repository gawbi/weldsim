# weldsim: OPTi3 용접 로봇 시뮬레이션

용접 협동로봇 뉴로메카 OPTi3 를 네 가지 이동 베이스에 올려, 같은 용접 작업 흐름을 돌리는 시뮬레이션입니다.
계산 부분은 순수 파이썬(numpy)이고, 물리와 영상은 Isaac Sim 6.2 에서 실행합니다.

포스코이앤씨 산학과제를 하면서 만든 시뮬레이션입니다. 같은 과제의 팀 저장소는 [Welding-Robot](https://github.com/seongbean/Welding-Robot)이고, 거기서 만든 용접선 보정 정책을 로봇개 구성에 가져다 썼습니다.

![데모 영상의 한 장면](docs/demo.gif)

데모 영상(2분 7초)은 [Releases](../../releases/tag/v1.0)에 있습니다.

| 구성 | 파이썬 계산 | Isaac 물리 | 경로 오차(RMS, 허용 1 mm) |
|---|---|---|---|
| ① 고정/레일 | 됨 | 됨 | 0.11 mm |
| ② 바퀴형 AMR | 됨 | 됨 (데크 세 구간, 철골 기둥 두 구간) | 0.21~0.22 mm |
| ③ 사족보행 로봇개 (Unitree B2) | 됨 | 됨 (계단을 올라가 서서 용접) | 0.12~0.13 mm |
| ④ 자석발 스파이더 | 됨 | 됨 (곡면 철판 위를 걸어 다니며 용접) | 0.36 mm |
| ④ 진공발 스파이더 (9% Ni강 탱크) | 됨 | 됨 (벽을 걸어 두 구간 용접) | 0.26~0.27 mm |

오차는 모두 Isaac 물리로 잰 값이고(2026-12-12, 바퀴형 AMR 과 진공발은 12-13), 도면 오차를 넣은 실행은 고정, AMR 기둥, 두 스파이더입니다. 기공 때문에 첫 검사에서 불합격한 구간은 보수 뒤 합격했습니다(AMR 데크 세 구간 중 하나와 기둥 두 구간 중 하나, 자석발 두 구간 중 하나, 진공발 세 구간 중 하나). 로봇개는 걷기에 학습 정책을 씁니다. 용접 경로는 표의 값 모두 학습 모델 없이 추적기로 따라간 것이고, 로봇개만 팀 저장소의 용접선 보정 정책으로 같은 시드를 한 번 더 돌려 0.10\~0.12 mm를 얻었습니다. 로봇개의 오차는 서는 자세를 고친 뒤 12-13에 시드 네 개로 다시 잰 값이고, 고치기 전에 한 번 잰 값은 0.24 mm였습니다([docs/TASKS.md](docs/TASKS.md)).

## 직접 만든 것과 받아 온 것

커밋은 공개한 날(2026-12-30)에 올린 것뿐이라 만든 과정이 기록에 남아 있지 않습니다. 저장소 안의 문서로 확인되는 것만 적습니다.

- 설계에서 정한 결정은 [docs/DECISIONS.md](docs/DECISIONS.md)에 날짜와 함께 남아 있습니다. 바퀴 로봇을 뉴로메카 MOBY-RP V3 로 정한 것, 건설현장 철골 기둥 이음을 대상에 넣은 것, 9% Ni강 탱크를 진공발로 걷는 로봇에 맡긴 것이 그 예입니다.
- Isaac 실행은 사람이 돌려 기록과 화면을 확인하는 방식으로 진행했습니다. 작업마다의 완료 기준과 잰 값은 [docs/TASKS.md](docs/TASKS.md)에 있습니다.
- 새로 쓴 것은 `weldsim/` 아래의 작업 흐름, 용접선과 홈 계산, 팔 기구학, 이동 베이스 네 가지, 검사와 기록, Isaac 연동, LLM 도구입니다. 로봇개의 걷기 정책은 Isaac Lab 으로 학습했습니다(`scripts/train_dog.py`).
- 받아 온 것은 뉴로메카 OPTi3 공식 URDF, MOBY-RP V3 공개 모델(`assets/moby/SOURCE.md`), Unitree B2 모델(`assets/b2/LICENSE`)입니다. 로봇개에서 쓰는 용접선 보정 정책 `base-v1` 은 [Welding-Robot](https://github.com/seongbean/Welding-Robot) 저장소의 것입니다.

## 한계와 공개본에서 뺀 것

- 아크, 용융풀, 열변형은 계산하지 않습니다. 비드 크기와 결함은 경험식과 규칙이라 경향만 맞습니다.
- 자석 힘(발마다 800 N), 마찰, 로봇개 다리 강성, 레이저 센서 사양은 **가정값**입니다. 실측이 필요합니다.
- WPS 는 시뮬레이션용이며 실제 시공에 쓸 수 없습니다. 9% Ni 강(연료탱크) WPS 는 예열과 층간 온도만 공개 자료 값이고 전류와 전압은 가정값입니다.
- 제철소는 가상입니다. 실제 제철소의 배치나 치수를 쓰지 않았습니다.
- 로봇 모델의 질량과 도달 거리가 카탈로그와 달라 뉴로메카 확인이 필요합니다. 나머지 확인 거리는 [docs/TASKS.md](docs/TASKS.md) 끝에 모았습니다.
- LLM 에이전트는 오프라인 실행기로만 돌려 봤고 Isaac 물리와는 아직 묶지 않았습니다.
- 용접 토치 CAD 는 공개본에서 뺐습니다. 화면에는 원통 두 개로 그린 단순한 모양이 나옵니다.
- 학습 정책 가중치 `assets/policy/base-v1.npz` 도 뺐습니다. 원본 저장소에 라이선스 표기가 없기 때문입니다. `--guide policy`와 그 테스트만 이 파일이 필요합니다.
- 발표 자료(`docs/slides/`)도 뺐습니다.

## 작업 흐름

```
WPS 검증 → PQR(조건 탐색) → 로봇 자격(경로 정확도)
  → [구간마다] 베이스 이동 → 안착, 흡착 확인 → 레이저로 홈 찾기 → 용접(다층) → 검사
  → 불합격이면 그 자리만 갈아내고 다시 용접(최대 2회) → 기록
```

- 긴 용접선은 `max_segment_m`(기본 0.5 m)씩 잘라 베이스를 옮겨 가며 용접합니다.
- 홈을 못 찾거나 흡착이 모자라면 아크를 켜지 않고 멈춥니다.
- 모든 실행은 JSON Lines 로 남고(`logs/`), 영상에 나오는 숫자는 이 기록에서만 읽습니다.

## 시작하기

### 파이썬만으로 (Isaac 불필요)

```bash
pip install numpy pytest pillow
python -m pytest -q tests
python run_offline.py --log-dir logs            # 여섯 조합 비교, 약 5분
python run_offline.py --base spider --surface ceiling
```

### Isaac Sim 에서

RAM 16 GB 에서는 Isaac 을 한 번에 하나만 켭니다. 작업별 메모리 사용량은 [docs/TASKS.md](docs/TASKS.md) 맨 위 표에 있습니다.

```bash
export OMNI_KIT_ACCEPT_EULA=YES
PY=~/isaacsim62_env/bin/python

# 1) 로봇 모델 변환 (처음 한 번)
$PY -m weldsim.isaac.import_urdf                # assets/opti3.usd
$PY -m weldsim.isaac.import_urdf --dog          # 로봇개 + OPTi3

# 2) 용접 실행. 기록은 logs/runs/, 동작은 logs/takes/*.npz 에 남는다
$PY -m weldsim.isaac.run_isaac --base fixed     --arm-usd assets/opti3.usd --headless
$PY -m weldsim.isaac.run_isaac --base amr       --arm-usd assets/opti3.usd --headless --segments 3
$PY -m weldsim.isaac.run_isaac --base quadruped --arm-usd assets/opti3.usd --headless
$PY -m weldsim.isaac.run_isaac --base spider    --arm-usd assets/opti3.usd --headless --surface shell

# 3) 영상. 2)에서 남긴 동작을 그대로 다시 그린다
$PY -m weldsim.isaac.shots K-S2 --take logs/takes/fixed_floor.npz     # 로봇 근접 컷
$PY -m weldsim.isaac.wide T-S1                                        # 단지 전경 컷
python scripts/check_hud.py                                           # 화면 숫자와 기록 대조
```

`--headless` 를 빼면 창이 뜹니다. 컷 목록과 각 컷의 설명은 [renders/SHOTLIST.md](renders/SHOTLIST.md) 에 있습니다.

## 폴더

```
weldsim/
  workflow.py  executor.py      작업 흐름과 실행기(파이썬 계산용)
  wps.py  seam.py  groove.py    용접 조건, 용접선과 위빙, 홈 단면
  kinematics.py  robot.py       팔 기구학, 로봇 교체 지점
  sensor.py                     레이저로 홈을 찾아 경로를 바로잡는다
  bead.py  inspection.py        비드 크기와 결함 규칙, 합격 판정
  records.py  stats.py  hud.py  기록, 누적 통계, 화면 글자
  bases/                        이동 베이스 네 가지
  site/                         가상 제철소: 구조물, 용접선, 공정 진척, 하늘
  agent/                        LLM 도구와 문서 검색
  isaac/                        Isaac Sim 연동 (이 폴더만 Isaac 파이썬에서 실행)
scripts/                        로봇개 학습, 일괄 실행, 검색 평가, 메모리 측정
config/wps/                     자세별 용접 조건 (시뮬레이션용 값)
docs/                           결정 사항, 작업 목록, 스토리보드, 검색용 문서
```

## LLM 에이전트

에이전트는 도구만 부르고 검증, 승인, 실행은 코드가 맡습니다.

```bash
ant auth login                                  # 또는 ANTHROPIC_API_KEY 설정
.venv-rag/bin/python -m weldsim.agent.llm "고로 2구역 수직 이음 진행해"
```

- 검증을 통과하고 근거 문서가 있는 WPS 만 고를 수 있습니다. 근거가 없으면 멈추고 사람에게 묻습니다.
- 아크를 켜거나 갈아내기 전에 사람의 승인(`approve_fn`)을 받습니다. 기본값은 거절입니다.
- 실제 Claude 로 세 번 돌려 봤습니다(2026-12-13): 보수까지 거쳐 합격 한 번, 승인이 없어 멈춤 한 번, 근거가 없어 멈춤 한 번. 오프라인 실행기로만 했고 Isaac 물리와는 아직 묶지 않았습니다.
