# 녹화 영상 객체 탐지와 3D 복원 예제

PC에서 녹화 영상을 입력하면 YOLO가 탐지한 객체를 영상에 표시하고 프레임별 결과를 CSV로 저장한다. 선택한 간격으로 원본 프레임을 추출해 COLMAP으로 카메라 자세와 3D 점군을 복원할 수 있다. 기존 Orange Pi 5의 RKNN 모델 평가와 stella_vslam 실험 결과는 [프로젝트 README](../../README.md)에 있다.

## 설치

Python 3.10–3.12와 테스트할 동영상 한 편을 준비한다. 아래 명령은 저장소 루트에서 시작한다.

```sh
cd examples/video-reconstruction
python -m venv .venv
```

| 셸 | 가상환경 활성화 |
| --- | --- |
| Windows PowerShell | `.\.venv\Scripts\Activate.ps1` |
| macOS / Linux (bash, zsh) | `source .venv/bin/activate` |

```sh
python -m pip install -r requirements.txt
```

아래 명령의 `input.mp4`는 준비한 영상 경로로 바꾼다. 기본 모델은 `yolo11n.pt`이며, 첫 실행 시 가중치를 다운로드한다. 이미 받은 가중치는 `--model`로 지정할 수 있다.

## 탐지 영상과 CSV 만들기

```sh
python detect_video.py --source "input.mp4" --no-display
```

결과는 `outputs/detected.mp4`와 `outputs/detected.csv`에 저장된다. CSV 한 행은 한 프레임의 탐지 한 건이다. 프레임 번호는 1부터, 영상 시각(초)은 0부터 시작한다. 각 행에는 클래스, 신뢰도, 원본 픽셀 좌표 `x1,y1,x2,y2`가 담긴다. 같은 객체가 여러 프레임에 보이면 여러 행에 기록된다.

**원본 프레임도 저장하려면** 다음처럼 실행한다. 처음 100프레임을 처리하며, 1·11·21번째처럼 10프레임 간격으로 주석 없는 JPEG를 저장한다.

```sh
python detect_video.py --source "input.mp4" --output outputs/preview.mp4 --max-frames 100 --extract-frames --frame-step 10 --no-display
```

프레임은 기본적으로 `outputs/frames/`에 쌓인다. 기존 프레임 폴더나 복원 폴더에 파일이 있으면 새 폴더에 `_2`, `_3` 등의 접미사를 붙인다. MP4와 CSV는 같은 출력 이름으로 재실행하면 덮어쓰므로 결과를 비교할 때는 `--output`에 다른 이름을 지정한다.

## COLMAP으로 점군 만들기

3D 복원에는 별도 설치한 COLMAP 실행 파일이 필요하다. `colmap`을 PATH에 추가하거나 `--colmap-executable`에 실행 파일의 전체 경로를 지정한다. 입력으로는 카메라가 이동하며 정적인 장면을 여러 각도에서 촬영한 영상이 적합하다. [COLMAP 설치 안내](https://colmap.github.io/install.html)

**희소 복원**은 원본 프레임에서 특징점을 추출하고 인접 프레임끼리 대응시킨다. 아래 예시는 CPU로 특징점을 추출하고 매칭한다.

```sh
python detect_video.py --source "input.mp4" --reconstruct sparse --colmap-no-gpu --output outputs/sparse-run.mp4 --no-display
```

기본 복원 폴더는 `outputs/reconstruction/`이다. 추출한 입력은 `images/`, 카메라 자세와 희소 모델은 `sparse/`, 3D 뷰어에서 열 수 있는 점군은 `sparse.ply`에 저장된다.

**밀집 복원**까지 실행하려면 COLMAP의 PatchMatch Stereo를 실행할 수 있는 GPU 환경에서 다음 명령을 사용한다. 융합한 점군은 해당 복원 폴더의 `dense/fused.ply`에 저장된다.

```sh
python detect_video.py --source "input.mp4" --reconstruct dense --output outputs/dense-run.mp4 --no-display
```

전체 옵션은 `python detect_video.py --help`로 확인할 수 있다.

## 실행 확인

Windows에서 Python 3.11.9, Ultralytics 8.4.210, OpenCV 4.14.0, COLMAP 4.2.1 CPU 빌드로 확인했다. 공개 건물 사진 11장을 800×600 영상으로 묶어 모든 프레임을 처리한 결과, 탐지 MP4와 CSV가 생성됐고 COLMAP이 11장 모두를 등록해 점 3,512개의 희소 PLY를 만들었다. 이 수치는 PC 예제의 실행 확인 결과다. GPU 밀집 복원은 이번 확인 범위에서 제외했다. [검증에 사용한 Sceaux Castle 사진](https://github.com/openMVG/ImageDataset_SceauxCastle)

## 출력 일치 테스트

이 예제 폴더에서 가상환경을 활성화한 뒤 아래 명령을 실행하면 기본 YOLO11n 모델로 CPU 추론을 수행하고 실제 MP4·CSV·JPEG를 검증한다. 테스트 결과물은 임시 폴더에서 검사한 뒤 정리한다. 이미 내려받은 가중치는 `--model`로 지정할 수 있다.

```sh
python tests/check_video_outputs.py
```

| 검사 대상 | 이 입력에서 확인한 내용 |
| --- | --- |
| MP4와 CSV | 출력 영상 24프레임을 디코딩했다. 3–22번째 프레임에서 고양이 한 건씩을 기록했고, 처음과 끝의 빈 4프레임에는 탐지 행이 없었다. |
| 시간과 박스 | 각 CSV 시각이 8 fps 입력의 프레임 번호와 맞았다. 입력·출력 영상의 픽셀 차이를 이용해 각 박스 네 변 길이의 80%를 초과하는 구간에서 테두리 위치가 일치하는지 검사했다. MP4 압축을 고려해 각 방향으로 2픽셀의 오차를 허용했다. |
| 추출 JPEG | 5프레임 간격으로 저장된 1·6·11·16·21번째 JPEG가 해당 원본 프레임을 같은 품질로 인코딩한 바이트와 일치했다. |

입력은 Stefan van der Walt의 CC0 고양이 사진 *Chelsea*를 회색 배경 안에서 이동·확대한 3초짜리 영상이다. 이 검사는 탐지 결과를 파일과 화면에 올바르게 기록하는지 확인한다. 드론 영상의 사람·차량 정확도는 프로젝트 README의 별도 평가 표에서 볼 수 있다. [원본 사진과 이용 조건](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.chelsea) · [테스트 입력 MP4](tests/moving-cat.mp4) · [검사 코드](tests/check_video_outputs.py) · [결과 GIF](../../figures/pc-detection-demo.gif)
