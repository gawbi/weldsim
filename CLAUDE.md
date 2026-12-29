# CLAUDE.md — weldsim 인계 문서

이 저장소는 claude.ai 대화에서 설계·초안을 만든 뒤 VS Code 로 인계된 프로젝트다.
작업을 시작하기 전에 이 파일과 `docs/` 의 세 문서를 읽는다.

1. `docs/DECISIONS.md` — 사람과 합의한 결정. 바꾸려면 먼저 사람에게 묻는다.
2. `docs/TASKS.md` — 작업 순서와 완료 기준. 위에서부터 진행하고, 끝날 때마다 상태를 갱신한다.
3. `docs/STORYBOARD.md` — 최종 목표인 데모(6막, 약 2분)·시연 영상의 샷 리스트와 웅장함 원칙.

## 한 줄 요약

뉴로메카 OPTi3 용접 협동로봇을 4가지 이동 베이스(고정·레일 / 바퀴형 AMR / 사족보행 로봇개 / 자석발 스파이더)에 올려,
같은 용접 워크플로우(WPS → PQR → 자격 → 이동 → 용접 → 검사 → 보수 → 기록)를 Isaac Sim 6.x 에서 돌리고,
가상 일관제철소 건설현장 데모 영상과 실제 시연영상을 만든다.

## 환경

- Ubuntu, Isaac Sim 6.x + Isaac Lab 3.x, RTX 5070 Ti Laptop (VRAM 12GB), RAM 48GB
- 순수 Python 부분: Python 3.10+, numpy, pytest
- Isaac 부분: pip 설치라 `./python.sh` 가 없다 → `~/isaacsim62_env/bin/python` (Isaac Sim 6.2.0, Python 3.12)
- 실측(2026-12-12): RAM 은 아직 16GB(48GB 예정). Isaac Lab 은 두 벌 있다:
  2.3.2 + Isaac Sim 5.1 (`conda activate isaaclab`, `~/IsaacLab`, Go2·G1 학습 이력 있음) / 3.0.0 + Isaac Sim 6.2.0 소스 빌드 (`~/Simulation`, 로봇개 B2 학습에 사용).
  16GB 에서는 Isaac 을 한 번에 하나만 켠다. 작업별 사용량은 `docs/TASKS.md` 맨 위 표

## 명령

```bash
python -m pytest -q tests                     # 순수 Python 테스트 (Isaac 불필요)
python run_offline.py --log-dir logs          # 여섯 조합 오프라인 비교 (약 5분)
~/isaacsim62_env/bin/python tests/test_isaac_scene.py              # USD 씬 함수 검사 (Isaac 창 없음)
~/isaacsim62_env/bin/python -m weldsim.isaac.import_urdf           # URDF → assets/opti3.usd
python3 scripts/memlog.py ~/isaacsim62_env/bin/python -m weldsim.isaac.run_isaac --base fixed --arm-usd assets/opti3.usd   # amr, quadruped, spider 도 같다. 건설현장 기둥은 --base amr --surface column --segments 2
~/isaacsim62_env/bin/python -m weldsim.isaac.shots K-S2 --take logs/takes/fixed_floor.npz   # 근접·시연 컷 (실행 기록을 다시 그림)
~/isaacsim62_env/bin/python -m weldsim.isaac.wide T-S1                                       # 단지 전경 컷
python scripts/check_hud.py                                                                  # 화면 숫자 = 기록 숫자 대조
```

## 구조

```
weldsim/
  wps.py, seam.py, kinematics.py, bead.py, inspection.py, records.py, workflow.py   # 공통 코어 (순수 Python)
  bases/        FixedBase, WheeledAMR, Quadruped, MagneticSpider, VacuumSpider       # 이동 베이스 (교체 지점 1)
  clearance.py  팔 겉면과 기둥·로봇 몸통 사이 거리 (바퀴 로봇에서 쓴다)
  fume.py       용접 흄 흡입 호스와 연기의 모양 (보기용. 포집률은 계산하지 않는다)
  workflow.py   KinematicExecutor  ↔  isaac/arm_driver.py IsaacArmExecutor          # 실행기 (교체 지점 2)
  agent/        TOOL_SPECS, WeldToolbox, 에이전틱 RAG, AutoRAGRetriever             # LLM 연결
  site/         가상 제철소: 구조물, 용접선, 공정 진척, 로봇 편성, 하늘
  isaac/        Isaac Sim 6.x 연동 (이 폴더만 Isaac 파이썬에서 실행)
  robot.py      URDF 경로, 링크 이름, 시작 자세                                     # 로봇 (교체 지점 3)
assets/moby/                    # 바퀴 로봇: 뉴로메카 MOBY-RP V3 공개 모델 (MIT). 출처·하중·가정은 SOURCE.md
assets/opti3/opti3.urdf         # 뉴로메카 공식 URDF + 단순 토치 모양. 출처·수정 내용은 파일 머리말
config/wps/*.json               # 자세별 WPS (시뮬레이션용). SM490 다섯 장은 자세만 다르고, 9%Ni 두 장(*_9Ni)은 예열·층간 온도만 다르다
docs/
```

## 반드시 지킬 규칙

1. **용접 실행층은 결정적으로.** 경로는 IK + 용접선 추적 + WPS 파라미터. 학습 모델(VLA 등)로 용접 경로를 만들지 않는다.
   예외 하나(2026-12-12 승인): 로봇개에서만, 추적기 값에서 0.3 mm 안에서 학습 정책 `base-v1` 이 보정을 낸다 (`weldsim/seam_policy.py`, DECISIONS.md).
   예외 둘(2026-12-13 승인): 아크가 켜져 있는 동안 신경망 `stripe/net-v1` 이 카메라 영상에서 레이저 줄을 읽는다 (`weldsim/stripe.py` 의 `Eye`). 홈 위치 계산과 놓치면 멈추는 장치는 그대로다.
2. **LLM 은 도구만 호출한다.** 안전장치는 코드에: WPS `validate()` 통과만 선택, 아크 시작 전 `approve_fn` 승인, 보수 횟수 제한. 이 장치들을 우회하거나 기본값을 '자동 승인'으로 바꾸지 않는다.
3. **근거 없으면 멈춘다.** 에이전틱 RAG 가 `no_evidence` 면 추측하지 말고 사람에게 묻는다.
4. **화면 숫자 = 기록 숫자.** 영상·대시보드의 수치는 `WeldRecord` jsonl 에서 읽는다. 연출용 숫자를 만들지 않는다.
5. **실제 제철소 배치도·치수 금지.** 가상 단지만.
6. **시연영상의 로봇 동작은 원본만.** AI 생성·합성 금지 (편집·자막·효과음·업스케일만 허용).
7. **VRAM 12GB.** 카메라는 필요한 컷에서만, 학습은 별도 headless, 로컬 LLM 을 같은 GPU 에 올리지 않는다.
8. **기록을 남긴다.** 새 기능도 조건·결과·근거를 jsonl 에 남긴다 (향후 모델 학습용 자산).

## 아직 확인 안 된 것 (`# VERIFY`)

- 네 베이스 모두 Isaac 물리에서 용접까지 완주했다 (2026-12-12).
- 카메라 결함 검출(`defect_eye.py`, 사진은 `isaac/replicator_defects.py`)은 합성 사진으로만 배우고 시험했다. 결함 모양·쇳물 알갱이·조명이 모두 가정이라 실제 용접부 성능은 모른다. 합격 판정에 쓰지 않는다.
- 에이전트(`agent/llm.py`)는 실제 Claude 로 세 번 돌려 봤다 (2026-12-13: 용접·보수까지 합격, 승인 없음에서 멈춤, 근거 없음에서 멈춤). 오프라인 실행기로만 했고 Isaac 물리와는 아직 묶지 않았다.
- Markr AutoRAG 는 PyPI 에 Legacy 표시. `.venv-rag` 에 0.3.28 로 고정해 검색까지 확인했다.
- 실제 OPTi3 URDF 와 카탈로그가 다르다: 링크 질량 합 8.06 ↔ 10.9 kg, 어깨~플랜지 약 0.70 ↔ 도달 0.94 m. 뉴로메카 확인 필요.
  코드의 하중 판정은 무거운 쪽(10.9 kg)을 쓴다.
- 토치 CAD 의 와이어 돌출은 60 mm, WPS 의 CTWD 는 15 mm. 실물을 재야 한다. 지금은 와이어 끝이 아크 점이 되게 맞췄다.
- 토치 질량 3 kg 과 관성, 관절 제어 게인은 가정값.
- 바퀴 로봇 하중이 한도에 꽉 찬다(기둥 작업 39.9 / 40 kg). 용접 전원·가스·와이어 공급기·팔 제어기는 싣지 않은 것으로 친다.
- `bead.py` 비드 크기·결함 규칙, AMR 정지 오차, 로봇개 다리 강성, 자석 흡착력(디딘 발마다 실제 800 N, 정격 1200 N, 프라이머 20 µm)과 마찰은 가정값. 전체 목록은 `docs/TASKS.md` 끝.

## 알려진 근사

- 아크·용융풀·열변형은 계산하지 않는다 (비드 = 경험식, 결함 = 규칙). 쇳물이 식으며 틈이 좁아지는 것만 오프라인 시험 조건으로 넣는다 (`run_offline.run` 의 `shrink_mm_kj`, T25).
- 자석 흡착 = 발마다 면 쪽으로 거는 힘. 틈이 벌어지면 논문 실측(1 mm 에서 약 7 %)에 맞춘 곡선대로 준다 (`bases/spider.py`, T27). 떨어짐과 미끄러짐은 물리 엔진의 접촉에서 나온다.
- 9% Ni강은 자석이 닿으면 강하게 자화돼 아크 용접이 안 될 수 있다 → 탱크는 자석발 대신 진공발로 걷는 스파이더(`bases/vacuum.py`)가 맡는다. 자화 자체는 계산하지 않는다.

## 작업 방식

- 작업 하나 = TASKS 의 항목 하나. 완료 기준을 테스트나 녹화로 증명한다.
- Isaac 코드를 바꾸면 사람이 실행하고 로그·스크린샷을 준다. 에러는 그대로 붙여 달라고 요청한다.
- 결정을 바꿔야 할 것 같으면 (예: 다른 로봇, 다른 데모 무대) 코드를 바꾸기 전에 사람에게 묻고, 합의되면 DECISIONS.md 를 갱신한다.
