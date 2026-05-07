# Gazebo 데모 실행 및 비디오 녹화 가이드

학습된 모델로 Gazebo에서 데모를 실행하고 비디오를 녹화하는 방법입니다.

---

## 방법 1: Matplotlib 3D 애니메이션 (권장, 가장 간단)

`test_env.py`는 Gazebo에 연결해 실제 로봇 동작을 수행한 뒤, **3D 링크/관절/TCP/목표**를 Matplotlib으로 시각화한 mp4/gif를 생성합니다.

### 1단계: Gazebo 실행

```bash
# X11 허용 (Gazebo GUI용, Linux/WSL)
xhost +local:docker

# Gazebo만 실행 (약 100초 대기 후 준비 완료)
docker compose up gazebo
```

### 2단계: 새 터미널에서 데모 실행

Gazebo가 완전히 뜬 후 (로봇 스폰 + joint_states 수신 가능 상태), **새 터미널**에서:

```bash
# Docker 컨테이너에서 test_env 실행
docker compose run --rm gazebo bash -c "
  cd /ros2_ws &&
  pip3 install 'numpy<2' matplotlib -q 2>/dev/null || true &&
  python3 src/rbpodo_rl/rbpodo_rl/test_env.py \
    --model runs/sac_P1_seed2136463248_20260318_050752/best_model/best_model.zip \
    --save runs/demo_rollout.mp4 \
    --n-episodes 3 \
    --no-show
"
```

- `--model`: 학습된 모델 경로 (best_model 또는 final_model)
- `--save`: 저장할 mp4/gif 경로 (runs/에 저장되면 호스트에서 바로 확인 가능)
- `--n-episodes`: 에피소드 수
- `--no-show`: GUI 창 없이 파일만 저장 (서버/배치용)

### 3단계: 결과 확인

`runs/demo_rollout.mp4` (또는 `demo_rollout_000.mp4`, `_001.mp4` …)가 생성됩니다.  
이 파일을 공유하시면 됩니다.

---

## 방법 2: 실제 Gazebo 화면 녹화

Gazebo 창 자체를 녹화하려면 **화면 캡처 도구**를 사용합니다.

### Windows

1. **Windows 게임 바**: `Win + G` → 녹화 버튼
2. **OBS Studio**: https://obsproject.com/ (무료)
3. **PowerToys Screen Recorder**: `Win + Shift + R`

### Linux / WSL

```bash
# ffmpeg로 화면 녹화 (Gazebo 창이 보이는 디스플레이에서)
ffmpeg -f x11grab -video_size 1920x1080 -framerate 30 -i :0.0+0,0 -c:v libx264 output.mp4
```

### Docker + X11 (WSL/VcXsrv)

Gazebo가 Docker에서 X11로 표시되는 경우, **호스트(Windows) 화면**에서 Gazebo 창을 녹화하면 됩니다.  
위 Windows 도구로 Gazebo 창만 선택해 녹화하세요.

---

## 사용 가능한 모델 경로

`runs/` 폴더에서 `best_model/best_model.zip` 또는 `final_model.zip`이 있는 run을 사용하세요.

| Run | 설명 |
|-----|------|
| `runs/sac_P1_seed2136463248_20260318_050752/best_model/best_model.zip` | 최근 P1 run |
| `runs/sac_P1_seed2053771879_20260317_060941/best_model/best_model.zip` | 300k 스텝 체크포인트 있음 |
| `runs/sac_P2_seed2060683171_20260317_080452/best_model/best_model.zip` | P2 run |

---

## reward-mode 일치

학습 stage(P1/P2/P3)는 내부적으로 `reward_mode="P"`를 사용합니다.  
`test_env`에서는 `--reward-mode P` (기본값)를 사용하면 됩니다.  
O/FT 단계 모델은 `--reward-mode O` 또는 `--reward-mode FT`로 지정하세요.

---

## 문제 해결

### joint_states 수신 실패

- Gazebo가 완전히 뜰 때까지 90~100초 정도 기다린 후 `test_env` 실행
- `docker compose up gazebo`가 실행 중인지 확인

### mp4 저장 실패 (FFMpegWriter)

```bash
# Docker 이미지에 ffmpeg 설치
apt-get update && apt-get install -y ffmpeg
```

또는 `.gif`로 저장:

```bash
--save runs/demo_rollout.gif
```

### Windows에서 Docker + Gazebo GUI

- WSL2 + VcXsrv 또는 X410 사용
- `DISPLAY` 환경 변수 설정 확인
