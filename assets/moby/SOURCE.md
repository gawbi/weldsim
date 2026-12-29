# 바퀴 로봇 모델의 출처

뉴로메카 **MOBY-RP V3** (바퀴 네 개가 저마다 방향을 트는 실내용 AMR).

| 무엇 | 어디서 | 쓴 값 |
|---|---|---|
| 겉모양(`meshes/*.stl`), 바퀴·팔 받침 자리, 부품 질량 | [neuromeka-robotics/moby-ros2](https://github.com/neuromeka-robotics/moby-ros2) 커밋 `8bd5c2a52d155e883e329f294fb87a6930f2aaaa` (MIT, `LICENSE.md`) | 바퀴 (±0.340, ±0.190) m, 바퀴 반지름 0.099 m, 팔 받침 (0.313, 0, 0.5235) m |
| 무게·가반하중·속도·크기 | [뉴로메카 카탈로그 v251205](https://s3.ap-northeast-2.amazonaws.com/landing.neuromeka.com/Korean_Catalog_v251205.pdf) 14쪽 | 180 kg, 가반 40 kg, 최대 1.0 m/s, 660×960×600 mm |
| 집진기 크기·무게 | [ABICOR BINZEL FES-200](https://www.binzel-abicor.com/PL/pol/products/extraction-technology/fume-extraction-systems/urzdzenia-odcigu-dymw-fes-200-fes-200-w3/) | 23 kg, 500×210×590 mm |
| 토치 흡입 부트의 생김새 | [ABICOR BINZEL xFUME ROBO](https://www.binzel-abicor.com/UK/eng/products/extraction-technology/xfume-robo-extraction-kit/) | 모양만 본떴다 |

우리가 정한 것 (제조사 자료에 없다):

- 공개 모델의 질량 합은 123 kg 이다. 카탈로그 180 kg 과의 차이 57 kg 은 배터리 등으로 보고 아래 틀에 더했다.
- OPTi3 를 얹은 것. 카탈로그에 적힌 협동로봇은 Indy7 이다.
- 기둥 작업용 25 cm 받침대(12 kg/m)와 덮개 위 집진기 자리.
- 색은 카탈로그 사진을 보고 칠했다. 집진기와 부트에는 상표를 넣지 않았다.
- 주행 속도는 0.5 m/s 로 낮춰 쓴다.

하중: 팔 10.9 + 공구 3 + 집진기 23 = 36.9 kg, 기둥 작업은 받침대 3 kg 을 더해 39.9 kg (한도 40 kg).
**용접 전원, 보호가스, 와이어 공급기, 팔 제어기, 집진기용 230 V 전원은 싣지 않았다.** 실제로는 케이블로 끌어오거나 따로 실어야 한다.
