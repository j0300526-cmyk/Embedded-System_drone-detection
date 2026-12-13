# 드론 영상 객체 탐지와 3D 매핑

## 1. 프로젝트 소개 및 핵심 요약

녹화한 드론 영상으로 **임베디드 보드가 작은 사람과 차량을 얼마나 잘 찾는지**, **카메라 한 대의 영상으로 이동 경로를 어디까지 복원할 수 있는지** 평가한 팀 프로젝트다. 저장소에는 Orange Pi 5와 stella_vslam의 실험 기록, 개인 PC에서 실행할 수 있는 영상 분석 예제가 있다.

| 핵심 질문 | 결과 |
| --- | --- |
| 더 큰 모델을 쓸 가치가 있었나? | YOLOv8n에서 YOLOv8s로 바꾸자 차량 AP50이 **0.140 → 0.245**로 높아졌다. 사람 평가 영상에서 프레임당 평균 NPU 추론 시간도 **38.93 → 54.49 ms**로 늘었다. |
| 추적이 끊긴 영상에서 무엇이 효과가 있었나? | DJI_0355에서 렌즈 설정과 처리 간격을 고정하고 시작점을 0초에서 12초로 옮기자 지도에 남은 키프레임이 **31 → 91개**로 늘었다. |
| 직접 실행해 볼 수 있는 기능은? | PC 예제에 영상을 넣으면 탐지 MP4와 CSV가 생성된다. COLMAP을 설치하면 같은 영상의 원본 프레임으로 3D 점군도 만들 수 있다. |

[PC 탐지 시연](#pc-탐지-시연) · [PC 예제 실행 가이드](examples/video-reconstruction/README.md) · [SLAM 발표자료 13장](docs/slam-presentation.pptx) · [실험 A–H 비교](docs/slam-experiments.md)

![DJI_0358과 DJI_0355의 녹화 영상에서 사람과 차량에 탐지 박스가 표시된 두 장면](figures/fig01_detection_examples.png)

*탐지 결과 화면. 초록색 박스는 모델의 출력이다. 정확도는 별도로 검수한 정답 라벨을 사용해 계산했다.*

## 2. 개발 배경 및 문제 정의

드론 영상에서는 사람이 화면의 작은 영역만 차지한다. 모델이 그린 박스만 검수하면 오탐은 보이지만, 박스조차 생기지 않은 사람은 셀 수 없다. 그래서 같은 프레임 전체를 사람이 다시 검수해 정답을 만들고, 세 모델에 동일한 평가 기준을 적용했다.

매핑에서도 지도 파일의 생성 여부만으로는 부족했다. 초반에 추적이 끊겨도 일부 특징점은 파일에 남기 때문이다. 렌즈 가정, 프레임 처리 간격, 영상 시작점을 바꾸면서 **키프레임 수와 실제로 지도에 연결된 영상 구간**을 함께 비교했다. [SLAM 실험 기록](docs/slam-experiments.md)

## 3. 주요 기능

| 범위 | 기능 | 확인할 자료 |
| --- | --- | --- |
| 보드 실험 | Orange Pi 5에서 일부 프레임을 추론하고 노트북에서 영상과 결과의 프레임 ID를 대조한 뒤 박스를 표시한다. | [전송 시험 기록](evidence/stream-check.json) |
| 단안 SLAM 실험 | 탐지 박스가 들어간 720p 영상에서 카메라 궤적과 정적인 장면의 희소 특징점 지도를 만든다. | [지도 결과 그림](figures/fig03_slam_point_map.png) |
| PC 예제 | 영상 파일에서 객체를 탐지해 MP4와 CSV를 저장한다. 지정한 간격으로 원본 JPEG를 추출하고 선택적으로 COLMAP 복원을 실행한다. | [영상 처리 코드](examples/video-reconstruction/detect_video.py) · [복원 코드](examples/video-reconstruction/colmap_pipeline.py) |

## 4. 기술 스택

| 적용 범위 | 기술 | 선택 이유와 용도 |
| --- | --- | --- |
| 보드 추론·표시 | Orange Pi 5, RKNN INT8, YOLOv8n·YOLO11n·YOLOv8s, SSH | 같은 NPU에서 모델 크기에 따른 정확도와 추론 시간을 비교했다. 노트북이 SSH 터널로 JPEG와 결과를 받아 표시를 담당했다. |
| 드론 영상 매핑 | stella_vslam, ORB 특징점, Docker, Pangolin | 단안 영상에서 프레임 사이의 공통 특징점을 따라 카메라 자세를 추정하고, 뷰어에서 궤적과 지도를 확인했다. |
| PC 예제 | Python, Ultralytics YOLO, OpenCV, COLMAP CLI | OpenCV로 읽은 한 프레임을 탐지와 원본 추출에 함께 쓴다. COLMAP은 순서가 있는 프레임으로 복원하고 다른 3D 도구에서도 열 수 있는 PLY를 출력한다. |

## 5. 시스템 아키텍처

```mermaid
flowchart TB
    subgraph board["Orange Pi 5 탐지 실험"]
        B1["녹화 영상"] --> B2["프레임 샘플링 · NPU 추론"]
        B2 --> B3["JPEG와 탐지 결과 전송"]
        B3 --> B4["노트북에서 프레임 ID 확인 후 표시"]
    end
    subgraph slam["단안 SLAM 실험"]
        S1["탐지 박스를 입힌 720p 영상"] --> S2["stella_vslam"]
        S2 --> S3["키프레임 궤적과 희소 지도"]
    end
    subgraph pc["PC에서 실행하는 예제"]
        P1["OpenCV로 읽은 영상 프레임"] --> P2["YOLO 탐지"]
        P2 --> P3["박스가 표시된 MP4와 CSV"]
        P1 --> P4["일정 간격으로 원본 JPEG 추출"]
        P4 --> P5["COLMAP 복원 · PLY 점군"]
    end
```

보드의 샘플링 설정은 입력 17프레임당 1장이다. 59.94 fps 영상 기준 목표는 초당 약 3.53장이다. 노트북은 박스를 그리기 전의 JPEG와 같은 프레임의 좌표를 받아 표시한다. [보드·노트북 상세 구성도](figures/architecture.png)

## 6. 핵심 기술 및 구현 방식

**한 프레임에서 두 가지 결과를 만든다.** PC 예제는 프레임을 읽자마자 추출 간격을 확인하고 필요한 원본 JPEG를 저장한다. 그다음 YOLO를 실행해 박스를 그린 MP4를 쓴다. 이 순서 덕분에 복원에 쓰는 사진에 PC 예제가 그린 박스가 섞이지 않는다. CSV 한 행은 한 프레임의 탐지 한 건이며, 프레임 번호·영상 시각·클래스·신뢰도·원본 픽셀 좌표를 담는다. [detect_video.py](examples/video-reconstruction/detect_video.py)

**영상의 순서를 복원에 활용한다.** 연속 프레임은 같은 장면을 공유하므로 COLMAP의 순차 매칭을 사용했다. 특징점 추출과 매칭을 거쳐 카메라 자세와 희소 모델을 구한 뒤 PLY로 변환한다. 밀집 모드는 이미지 왜곡 보정, 스테레오 깊이 추정, 점군 융합을 추가로 호출한다. [colmap_pipeline.py](examples/video-reconstruction/colmap_pipeline.py)

<details>
<summary>디렉터리 구조와 변경 이력</summary>

| 경로 | 내용 |
| --- | --- |
| [examples/video-reconstruction/](examples/video-reconstruction/) | PC 예제 소스, 의존성, 설치·실행 가이드, 출력 일치 테스트 |
| [evidence/](evidence/) | 모델별 측정값, F1 동점 재평가, 프레임 전송 시험 JSON |
| [docs/](docs/) | SLAM 실험 A–H의 조건·해석과 발표 슬라이드 |
| [figures/](figures/) | 탐지·검수·매핑 그림, 캡션, 보드 구성도 |

저장소에는 프로젝트 요약과 연구 그림이 먼저 올라왔고, 이후 평가 기록과 SLAM 실험표, 실행 가능한 PC 예제가 차례로 추가됐다. 커밋은 자료의 공개 순서를 보여준다. [초기 그림과 요약](https://github.com/j0300526-cmyk/Embedded-System_drone-detection/commit/5ee465afb085edc6da9a736766e77f647d5f6c03) · [평가 자료 추가](https://github.com/j0300526-cmyk/Embedded-System_drone-detection/commit/fbd38c8abe20f49039ac5c20308ec5e47dfc0d85) · [PC 예제 추가](https://github.com/j0300526-cmyk/Embedded-System_drone-detection/commit/ba1a00d45b45d2c236b3efa4854693eef355d7dc)

</details>

## 7. 기술적 문제와 해결 과정

| 관찰한 문제 | 바꾼 점과 확인한 결과 |
| --- | --- |
| 모델이 놓친 객체가 검수 대상에서 빠졌다. | YOLO11x로 초안을 만든 뒤 사람이 프레임 전체에서 박스를 추가·삭제하고 클래스를 교정했다. 사람 212개, 차량 662개의 정답 라벨로 재현율을 계산했다. [검수 화면과 설명](figures/FIGURE_CAPTIONS.md) |
| 신뢰도 동점 그룹의 중간에서 최대 F1을 고르면 실제 임계값으로 같은 결과를 낼 수 없었다. | 같은 점수를 가진 예측을 한꺼번에 포함해 다시 계산했다. YOLOv8s의 사람 최대 F1은 0.359에서 0.354로 조정됐다. AP50과 최대 재현율은 동일했다. [재평가 기록](evidence/f1-audit.json) |
| DJI_0355의 여러 설정에서 약 9초에 추적을 잃었다. | B–E 실험에서는 렌즈나 특징점 설정을 조정해도 회복하지 못했다. B와 같은 설정에서 시작점만 12초로 옮긴 F 실험은 랜드마크가 710개에서 1,401개로 늘었다. 초기 장면의 움직임이 원인인지는 추가 검증이 필요하다. [조건별 비교표](docs/slam-experiments.md) |

## 8. 테스트 및 검증 결과

### Orange Pi 5 탐지 성능

사람은 DJI_0351의 30프레임, 차량은 DJI_0358의 19프레임에서 평가했다. AP50은 예측 박스와 정답 박스가 IoU 0.5 이상 겹칠 때 일대일 대응시켜 계산한 클래스별 AP다. 최대 재현율은 저장된 예측 후보에서 관찰한 값이다. [모델별 평가 JSON](evidence/detection-metrics.json)

| INT8 모델 | 사람 AP50 | 사람 최대 재현율 | 차량 AP50 | 차량 최대 재현율 | 평균 NPU 시간¹ |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLOv8n | 0.199 | 25.0% | 0.140 | 21.9% | 38.93 ms |
| YOLO11n | 0.184 | 23.1% | 0.134 | 22.5% | 43.45 ms |
| YOLOv8s | 0.254 | 29.7% | 0.245 | 33.2% | 54.49 ms |

¹ DJI_0351에서 측정한 프레임당 추론 시간. 별도의 DJI_0355 전송 시험에서는 노트북이 서로 다른 프레임 6장을 수신했고, ID가 어긋난 결과를 거부했다. 장시간 전송률과 카메라 입력부터 표시까지의 지연은 측정하지 않았다. [전송 시험 기록](evidence/stream-check.json)

<details>
<summary>정답 라벨 검수 화면 보기</summary>

![실제 프레임과 정답 라벨로 재현한 오프라인 검수 화면](figures/fig02_gt_review_example.png)

</details>

### stella_vslam 지도와 PC 예제

| 실행 조건 | 확인한 결과 |
| --- | --- |
| DJI_0355 · 12초 시작 · 매 프레임 처리 | 키프레임 105개, 랜드마크 1,691개. 전체 208초 중 약 77초(37%)가 지도에 연결됐다. |
| DJI_0358 · 12초 시작 · 매 프레임 처리 | 키프레임 153개, 랜드마크 3,456개. 전체 151초 중 약 105초(70%)가 연결됐고 추적 상실 5회 중 4회 회복했다. |
| PC 예제 · Windows · CPU용 COLMAP 4.2.1 | 공개 건물 사진 11장을 묶은 영상으로 탐지 MP4와 CSV를 생성했다. 희소 복원에서 11장 모두 등록됐고 PLY에 점 3,512개가 기록됐다. [실행 환경과 입력 자료](examples/video-reconstruction/README.md) |

지도 연결 시간은 실행 로그의 프레임 번호를 영상 시각으로 환산한 추정치다. 아래 그림에는 DJI_0358 뷰어의 표시용 점 3,301개와 키프레임 위치 153개가 들어 있다. 원본 랜드마크 수와 표시용 점 수가 다른 이유는 기록에서 확인되지 않았다. [그림 설명](figures/FIGURE_CAPTIONS.md)

![DJI_0358의 카메라 궤적과 희소 점군을 평면과 3차원에서 본 결과](figures/fig03_slam_point_map.png)

<details>
<summary>PC 예제에서 생성한 COLMAP 점군 보기</summary>

![Sceaux Castle 사진 11장으로 복원한 특징점의 정면 및 평면 투영과 촬영 순서별 카메라 위치](figures/pc-colmap-projections.png)

푸른 점은 희소 PLY의 특징점, 주황색 선은 사진 순서대로 이은 카메라 중심이다. 두 그림은 여섯 번째 사진의 카메라를 기준으로 같은 장면을 정면과 위에서 본 것이다. 축은 상대 단위이며, 중앙 분포가 보이도록 표시 범위를 확대했다. 점 3,512개는 전체 PLY 기준이다. [입력 사진 · Pierre Moulon, Sceaux Castle](https://github.com/openMVG/ImageDataset_SceauxCastle)

</details>

### PC 탐지 시연

![왼쪽은 테스트 입력 영상, 오른쪽은 YOLO가 박스를 그린 MP4. 하단에 같은 프레임의 CSV 좌표가 표시된다.](figures/pc-detection-demo.gif)

24프레임 테스트 영상에서 고양이가 보이는 20프레임 모두 CSV 좌표와 화면의 박스가 일치했고, 빈 4프레임에는 탐지 기록이 없었다. 한 프레임의 CSV 좌표를 일부러 옮겨 보니 테스트가 해당 프레임의 오류를 잡았다. GIF는 고양이가 처음 등장하는 3번째 프레임부터 재생한다. [테스트 코드](examples/video-reconstruction/tests/check_video_outputs.py) · [재실행 방법과 입력 출처](examples/video-reconstruction/README.md#출력-일치-테스트)

<!-- 시연 영상 링크 위치: 영상 입력부터 CSV, 희소 점군 확인까지 이어지는 녹화본. -->

<a id="내-영상으로-실행하기"></a>

## 9. 프로젝트 실행 방법

아래 명령은 PC용 예제를 실행한다. Python 3.10–3.12와 입력 영상 한 편을 준비한다.

```sh
git clone https://github.com/j0300526-cmyk/Embedded-System_drone-detection.git
cd Embedded-System_drone-detection/examples/video-reconstruction
python -m venv .venv
```

Windows PowerShell에서는 `.\.venv\Scripts\Activate.ps1`, macOS·Linux에서는 `source .venv/bin/activate`로 가상환경을 활성화한다. 다음 명령의 `input.mp4`를 영상 경로로 바꾼다. 기본 가중치 `yolo11n.pt`는 첫 실행 시 다운로드한다.

```sh
python -m pip install -r requirements.txt
python detect_video.py --source "input.mp4" --no-display
```

`outputs/detected.mp4`와 `outputs/detected.csv`가 생성된다. 3D 점군까지 만들려면 COLMAP을 별도로 설치한 뒤 다음 명령을 실행한다. 원본 프레임은 기본 10장 간격으로 추출하고, 희소 점군은 첫 실행 기준 `outputs/reconstruction/sparse.ply`에 저장한다.

```sh
python detect_video.py --source "input.mp4" --output outputs/sparse-run.mp4 --reconstruct sparse --colmap-no-gpu --no-display
```

입력 영상에 맞게 프레임 간격을 바꾸거나 COLMAP 경로를 지정할 수 있다. 같은 MP4·CSV 출력 이름으로 재실행하면 이전 결과를 덮어쓴다. [전체 옵션과 밀집 복원 실행법](examples/video-reconstruction/README.md)

## 10. 한계점 및 향후 개선 방향

- **탐지 일반화.** 가장 높은 재현율에서도 평가 표본의 사람·차량을 약 3분의 2 이상 놓쳤다. 촬영 고도와 배경이 다른 영상을 별도 검증 세트로 확보해야 모델 선택이 다른 환경에서도 유효한지 판단할 수 있다.
- **실시간 처리.** 보드의 샘플링 목표와 NPU 시간만으로 비행 중 처리율을 알 수 없다. 다음 검증에서는 장시간 실행 중 누락 프레임과 입력부터 표시까지의 지연을 함께 기록할 필요가 있다.
- **지도 정확도.** 단안 영상과 근사 렌즈값으로 만든 지도는 상대 스케일이다. 실제 카메라 보정값과 기준 궤적을 확보해 거리 오차를 측정하는 것이 다음 단계다. 탐지 객체의 3D 위치를 지도에 표시하는 작업도 후속 과제로 남아 있다.
- **PC 복원 범위.** 실행을 확인한 경로는 CPU 희소 복원까지다. 밀집 복원 코드는 GPU 환경에서 끝까지 실행해 점군 출력을 확인해야 한다.
