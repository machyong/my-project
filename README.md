# Leisaac HD — GR00T VLA Fine-tuning for Shape-Insertion Task

> Isaac Lab 시뮬레이션 환경에서 SO101 리더 암으로 데이터를 수집하고, GR00T N1.5를 파인튜닝하여 HD 로봇이 3가지 도형을 구멍에 삽입하는 태스크를 학습시킨 프로젝트입니다.  
> 진행 기간: 2025.03 ~ 2025.05 | 협력: 로보시지

---

## 데모 영상

> [![데모 영상](https://img.youtube.com/vi/FRMOiB7u0nc/0.jpg)](https://youtu.be/FRMOiB7u0nc)

---

## 프로젝트 개요

HD 로봇이 **빨강(원형) · 초록(육각형) · 파랑(사각형)** 3가지 도형 큐브를 각각의 해당 구멍에 순서대로 삽입하는 조작 태스크입니다.

시뮬레이션 환경 구축 → 텔레오퍼레이션 데모 수집 → 데이터셋 변환 → GR00T 파인튜닝 → 정책 평가까지 전체 파이프라인을 단독으로 설계 및 구현하였습니다.

---

## 기술 스택

| 분류 | 사용 기술 |
|---|---|
| 시뮬레이션 | NVIDIA Isaac Lab / Isaac Sim, OpenUSD |
| 로봇 하드웨어 | HD 로봇, SO101 Leader/Follower (Feetech STS3215) |
| VLA 모델 | NVIDIA GR00T N1.5 (LoRA Fine-tuning) |
| 데이터셋 | LeRobot Dataset v3, HDF5, Hugging Face Hub |
| 학습 프레임워크 | PyTorch, LeRobot |

---

## 전체 파이프라인

```
1. 환경 구축
   Isaac Lab에 HD 로봇 USD 씬 등록
   도메인 랜덤화 · 종료 조건 · 카메라 설정

        ↓

2. 데모 데이터 수집
   SO101 Leader arm 텔레오퍼레이션 → HDF5 저장
   성공 에피소드만 필터링 (총 300 에피소드)

        ↓

3. 데이터셋 변환
   IsaacLab HDF5 → LeRobot Dataset v3
   이미지 리사이즈(480×640) → Hugging Face Hub 업로드

        ↓

4. GR00T N1.5 파인튜닝
   LoRA rank 16, 100,000 steps
   배치 크기 4, gradient accumulation 4

        ↓

5. 정책 평가
   추론 서버(ZMQ) 실행 → Isaac Lab 환경에서 100 에피소드 평가
```

---

## 실험 결과

태스크는 3가지 도형을 **순서대로 연속 삽입**하는 구조입니다.  
앞 단계가 실패하면 이후 단계도 실패하므로 연계 성공률이 누적 감소합니다.

| 달성 단계 | 성공률 |
|---|---|
| 1번 큐브 삽입 성공 | **90% 이상** |
| 1 · 2번 큐브 연속 성공 | **약 70%** |
| 1 · 2 · 3번 모두 연속 성공 | **10% 미만** |

- 학습 스텝: 100,000
- 데모 에피소드: 300개
- 평가 라운드: 100 에피소드

> 3번 연속 성공률이 낮은 원인으로 너무 긴 테스크 수행 시간을 원인으로 생각했습니다.

---

## 주요 구현 내용

### 1. HD 태스크 환경 설계 (`source/leisaac/leisaac/tasks/hd/`)

- Isaac Lab `ManagerBasedRLEnv` 기반 커스텀 태스크 환경 구성
- 3개 큐브(Cube_red / Cube_green / Cube_blue) 각각의 삽입 성공 조건 정의
- `domain_randomization`으로 큐브 초기 위치 랜덤화
- OpenUSD 씬 파일에서 서브 에셋 자동 파싱

### 2. SO101 Leader 디바이스 연동 (`source/leisaac/leisaac/devices/lerobot/so101_leader.py`)

- Feetech STS3215 6축 모터 버스 통신 구현
- 캘리브레이션 자동화 (관절 범위 자동 탐색 및 JSON 저장)
- 토크 비활성화 → 위치 제어 모드 전환 흐름 구현

### 3. 데이터 변환 파이프라인 (`scripts/convert/isaaclab2lerobotv3.py`)

- IsaacLab HDF5 포맷을 LeRobot Dataset v3로 변환
- 프레임 단위 스트리밍 처리로 대용량 데이터 메모리 절약
- 불완전 에피소드(액션 없음 / 실패 / 10프레임 미만) 자동 필터링
- 이미지 리사이즈 및 Hugging Face Hub 자동 업로드 지원

### 4. GR00T 정책 평가 (`scripts/evaluation/policy_inference.py`)

- ZMQ 기반 추론 서버-클라이언트 구조
- GR00T N1.5 / N1.6 / LeRobot / OpenPI 다중 정책 지원
- 에피소드 성공률 실시간 집계 및 출력

---

## 설치 및 실행

### 환경 설정

```bash
# Isaac Lab 설치 후
conda activate leisaac
cd ~/leisaac
```

### 1. 텔레오퍼레이션으로 데이터 수집

```bash
python scripts/evaluation/teleop_se3_agent.py \
    --task=LeIsaac-HD-v0 \
    --teleop_device=so101leader \
    --port=/dev/ttyACM0 \
    --num_envs=1 \
    --device=cuda \
    --enable_cameras \
    --record \
    --dataset_file=./datasets/demo.hdf5
```

### 2. LeRobot 데이터셋 변환

```bash
python scripts/convert/isaaclab2lerobotv3.py \
    --task_name=LeIsaac-HD-v0 \
    --repo_id=<HF_USERNAME>/<DATASET_NAME> \
    --hdf5_root=./datasets \
    --hdf5_files=demo.hdf5 \
    --image_height=480 \
    --image_width=640 \
    --push_to_hub
```

### 3. 정책 평가

```bash
# 추론 서버 실행 (별도 터미널)
python scripts/inference_service.py \
    --model-path <MODEL_PATH> \
    --embodiment-tag new_embodiment \
    --data-config so100_dualcam \
    --port 5555 \
    --server

# 평가 실행
python scripts/evaluation/policy_inference.py \
    --task=LeIsaac-HD-v0 \
    --eval_rounds=100 \
    --policy_type=gr00tn1.5 \
    --policy_host=localhost \
    --policy_port=5555 \
    --policy_language_instruction="Insert the cubes in the hole" \
    --device=cuda \
    --enable_cameras
```

---

## 프로젝트 구조

```
.
├── source/leisaac/leisaac/
│   ├── tasks/hd/                  # HD 태스크 환경 설정
│   ├── assets/scenes/             # USD 씬 설정
│   ├── devices/lerobot/           # SO101 Leader 디바이스
│   └── utils/                     # 유틸리티
├── scripts/
│   ├── evaluation/                # 텔레오퍼레이션 · 정책 평가
│   └── convert/                   # HDF5 → LeRobot 변환
└── assets/
    └── scenes/hd/                 # HD 로봇 CAD (STL)
```
