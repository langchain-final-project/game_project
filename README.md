# 까망이와 유령 저택

**Kkamang Ghost Manor**는 고양이 까망이가 12개의 방을 탐험해 온기와 물건을 모으고, 유령 친구들의 기억을 되찾는 Pygame 게임입니다. 회수한 온기, 귀환에 걸린 시간, 남은 용기가 점수에 반영되고, 친구별 호감도에 따라 여섯 가지 엔딩을 볼 수 있습니다.

[게임 실행](#게임-실행) · [플레이 방법](#플레이-방법) · [강화학습 결과](#강화학습-결과) · [개발과 검증](#개발과-검증)

## 게임 실행

Python 3.12를 기준으로 합니다. 일반 실행에 필요한 패키지는 [pygame-ce](requirements.txt)입니다.

```bash
git clone https://github.com/langchain-final-project/game_project.git
cd game_project
```

**macOS / Linux**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python main.py
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

실행 스크립트도 제공됩니다. Windows는 [RUN_WINDOWS.bat](RUN_WINDOWS.bat), macOS와 Linux는 [run.sh](run.sh)를 사용합니다.

## 플레이 방법

1. 제한 시간 안에 방을 탐색하며 **온기 4점 이상**을 모읍니다. 온기는 밟으면 자동으로 수집됩니다.
2. 필수 물건이 있는 칸에서 **E**를 눌러 물건을 회수합니다. 일부 방에서는 이때 추격 유령이 움직이기 시작합니다.
3. 출발점으로 돌아와 **E**를 누르면 성공합니다. 시간이 끝나거나 용기 3을 모두 잃으면 실패합니다.

| 조작 | 동작 |
| --- | --- |
| 방향키 / WASD | 이동·메뉴 선택 |
| E | 필수 물건 회수·샛문 장치 조작·귀환 |
| Space | 탐사 중 대기·장면에서 다음 |
| Enter | 메뉴 확인·장면에서 다음 |
| Esc | 일시 정지·뒤로·장면 넘기기 |

성공 점수는 **온기 60 + 속도 25 + 용기 15**, 총 100점입니다. 45·65·85점부터 별을 각각 1·2·3개 받습니다. 대표 기억의 성적은 보송의 온기, 도레의 속도, 이파리의 용기 호감도에 반영됩니다. 12개 방을 완료하고 각 방의 점수 있는 대표 기억이 준비되면 호감도가 70 이상인 친구의 수와 조합에 따라 엔딩이 결정됩니다.

[12개 방 설정](data/levels/index.json) · [점수 계산](kkamang/scoring.py) · [호감도와 엔딩](kkamang/likes.py) · [엔딩 화면](reports/latest/ending_board.png)

<details>
<summary>탐사 아이템과 연습 모드</summary>

- 자석은 13틱 동안 주변 3×3 범위의 1점 온기를 모읍니다. 3점 온기는 직접 밟아야 합니다.
- 무적 아이템은 10틱 동안 유령 접촉 피해를 막습니다. 샛문은 장치가 있는 칸에서 E를 눌러 엽니다.
- 여유 모드는 제한 시간을 1.5배로 늘립니다. 성공한 방은 수집장의 연습 기록에 남습니다.
- 수집장에는 조건을 달성해 해금하는 외형 24종과 필수 물건 그림 12종이 있습니다. [수집 목록](assets/art/collection/catalog.json)

</details>

## 강화학습 결과

발표 실험에서는 같은 12개 맵과 점수 규칙으로 전 스테이지를 플레이하는 A2C와 PPO 정책을 학습했습니다. 각 알고리즘은 무작위 초기화에서 **학습 시드 11로 한 번씩** 시작했고, 최대 학습 예산은 4개 환경의 정책 결정 수를 합해 1,000만 스텝이었습니다.

아래 표는 **유령의 초기 위상을 고정하고, 맵마다 한 판씩 가장 확률이 높은 행동을 선택한 평가**의 결과입니다.

| 발표 지표 | A2C 선정 모델 | PPO 발표용 모델 |
| --- | ---: | ---: |
| 체크포인트 학습 스텝 | 9,709,436 | 9,609,344 |
| 귀환 성공 | 12/12 | 11/12 |
| 85점 이상으로 귀환 | **12/12** | **9/12** |
| 전체 맵 평균 점수 | 97.42 | 86.75 |

A2C의 최종 확률 행동 평가에서는 맵당 40판씩 두 세트에서 90% 기준을 충족한 맵이 **10/12**였습니다. 기준에 미달한 맵은 Stage 9와 12였습니다. PPO의 발표용 체크포인트와 확률 행동 평가까지 고려해 자동 선정한 체크포인트는 아래 실행 안내에서 확인할 수 있습니다. 이 비교의 범위는 고정된 초기 조건과 알고리즘별 단일 학습 실행입니다.

- **평가 기록** [A2C 선정 모델](ppo_2388/shared_snapshot/selected_evaluation.json) · [A2C 최종 확률 평가](ppo_2388/shared_snapshot/results.json) · [PPO 발표용 모델](ppo_2388/trained_snapshot/greedy_selected_evaluation.json)
- **발표 자료** [학습 곡선](reports/presentation/ppo_maxprob_20261103/maxprob_learning_curve.png) · [곡선 데이터](reports/presentation/ppo_maxprob_20261103/learning_curve_data.csv) · [Stage 9 A2C](reports/presentation/stage09_gifs_20261103/stage09_a2c_greedy.gif) · [Stage 9 PPO](reports/presentation/stage09_gifs_20261103/stage09_ppo_greedy.gif)
- **실행 안내** [PPO 설치와 사용법](ppo_2388/README.md) · [저장 모델과 체크포인트](ppo_2388/trained_snapshot/README.md) · [실험 결과 상세](PPO_RESULTS.md)

### 발표용 PPO 모델 실행

[실험 의존성](ppo_2388/requirements.txt)을 설치한 가상환경에서 실행합니다. Stage 9는 발표에서 두 모델을 비교한 방입니다.

```bash
cd ppo_2388
python run.py watch --run trained_snapshot --model checkpoints/round_096_step_0009609344.zip --stage 9
```

### 게임 환경과 학습 환경

| 환경 | 관측 | 행동 |
| --- | --- | --- |
| 본편 실시간 Gym `RealtimeMansionEnv` | 623차원 | 이동 4방향·대기·상호작용 |
| 본편 격자 Gym `MansionEnv` | 620차원 | 이동 4방향·대기·상호작용 |
| 발표 실험 `UnifiedMansionEnv` | 2,388차원 | 이동 4방향·대기, 상호작용은 자동 처리 |

본편 Gym 연동에는 [RL 의존성](requirements-rl.txt)이 필요합니다. 발표 실험은 학습용 [게임 소스 스냅샷](ppo_2388/game_source)을 사용합니다. 자동 상호작용과 이동·충돌 처리에 본편과 차이가 있으며, 정책 결정 한 번은 최대 18 물리 프레임 동안 적용됩니다. 학습 보상은 [실험 환경 코드](ppo_2388/a2c_game/environment.py)에, 본편 Gym의 관측과 보상은 [본편 환경 코드](kkamang/env.py)에 정의돼 있습니다.

## 개발과 검증

| 경로 | 내용 |
| --- | --- |
| [main.py](main.py), [kkamang/](kkamang) | 게임 진입점, 규칙, 화면, 저장, Gym 환경 |
| [data/levels/](data/levels), [assets/](assets) | 12개 레벨과 관측 계약, 게임 자산 |
| [tests/](tests), [tools/](tools), [validation/](validation) | 회귀 검사, 검증 도구, 기준 경로 |
| [ppo_2388/](ppo_2388), [reports/presentation/](reports/presentation) | 실험 코드, 저장 모델, 평가 및 발표 자료 |

게임용 가상환경에서 개발 의존성을 설치하고 아래 명령을 실행합니다.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
python tools/check_level_schema.py
python tools/replay_validation.py
python main.py --headless --no-audio --frames 5 --dev-stage 7
```

[게임 CI](.github/workflows/test.yml)는 Windows와 Ubuntu에서 게임 테스트, 레벨 스키마, 격자 기준 경로 재생, 헤드리스 실행을 확인합니다. [PPO 학습을 병합한 커밋의 CI](https://github.com/langchain-final-project/game_project/actions/runs/41799691768)와 [2026-10-20 로컬 검증 기록](reports/latest/verification.json)을 볼 수 있습니다. 저장 모델의 검사 절차는 [모델 실행 안내](ppo_2388/trained_snapshot/README.md)에 있습니다.

<details>
<summary>개발 미리보기와 저장·배포</summary>

- `python main.py --dev-stage 7`로 특정 방을, `python main.py --dev-likes happy_all`로 엔딩 흐름을 미리 볼 수 있습니다. 개발 미리보기는 임시 저장을 사용합니다.
- 게임 버전은 `0.2.0`, 규칙은 `cat_mansion_0_2`, 저장 형식은 버전 5입니다. 일반 저장은 운영체제의 사용자 데이터 폴더 아래 `KkamangManor/save_v02.json`을 사용합니다. `--save-path <경로>`로 일반 실행의 저장 위치를 지정할 수 있습니다. 저장을 불러올 때 이전 형식은 이관하고, 손상된 파일은 백업하며, 더 높은 버전의 저장은 덮어쓰지 않습니다.
- Windows 배포는 [BUILD_WINDOWS.bat](BUILD_WINDOWS.bat)와 [KkamangManor.spec](KkamangManor.spec), [빌드 의존성](requirements-build.txt)을 사용합니다. 빌드 후 `dist/KkamangGhostManor/` 폴더 전체를 전달합니다.

</details>

## 자산 출처

- **그림과 글꼴** [제공 원화와 해시](assets/provenance/art/user_art_manifest.json) · [기억 원화 제작 기록](assets/provenance/art/memory_generation.json) · [Noto Sans KR 라이선스](assets/fonts/OFL.txt) · [Nanum Myeongjo 라이선스](assets/fonts/OFL-NanumMyeongjo.txt)
- **탐험·엔딩 BGM** 프로젝트 악보에 Versilian Studios LLC 및 VCSL contributors의 Kawai 그랜드 피아노 샘플을 사용했습니다. CC0-1.0, 소스 커밋 `c1ea7bcc3c7309650ab0da9d15c9cd1fbc4a4c7e`. [VCSL 원본](https://github.com/sgossner/VCSL) · [악보와 렌더 기록](assets/provenance/audio_scores/)
- **쉼터 BGM** 제공 음원 태그에 Alexander Holm의 Salamander Grand Piano 샘플이 표기돼 있습니다. 개별 환경음 출처는 확인되지 않았습니다. [샘플](https://github.com/Tonejs/audio/tree/master/salamander) · [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)
- **유령 접촉 효과음** 제공 음원 태그에 tuberatanka의 고양이 울음과 합성 유령 소리가 표기돼 있습니다. [Freesound 110011](https://freesound.org/people/tuberatanka/sounds/110011/) · [CC0](https://creativecommons.org/publicdomain/zero/1.0/)

[음원 변환과 원문 태그](assets/provenance/audio/) · [외부 자산 라이선스](assets/licenses/) · [음원 재제작 도구](tools/audio/)
