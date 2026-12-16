<img src="docs/readme/banner.png" width="100%" alt="SEED — 실제 영상 정상 판정 비율 0.5%에서 16.3%로, 운동성 예측 오차 6.90%p, KKITS 2026 제1저자 논문">

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white) ![YOLO11](https://img.shields.io/badge/YOLO11-Ultralytics-00FFFF) ![EfficientNet-B3](https://img.shields.io/badge/EfficientNet--B3-555555) ![Flask](https://img.shields.io/badge/Flask-000000?logo=flask&logoColor=white)

**한국어** | [English](README.en.md)

</div>

> [!IMPORTANT]
> 학술 목적의 캡스톤 프로젝트입니다. 의료기기가 아니며 진단을 대신하지 않습니다.

## 한눈에 보기

<table>
<tr><th width="110" align="left">기획 의도</th><td>검사자마다 결과가 다르고 시간이 오래 걸리는 정자 판독을 AI로 영상 하나에서 자동화하자</td></tr>
<tr><th align="left">기간 · 인원</th><td>2026.03 ~ 06 (15주) · 5인 팀 · 융합캡스톤디자인 I</td></tr>
<tr><th align="left">기술 스택</th><td>Python 3.10 · PyTorch · YOLO11 · ByteTrack · EfficientNet-B3 · Flask</td></tr>
<tr><th align="left">내 역할</th><td><b>형태 분석 모델 담당 · 모듈 통합(공동)</b><br>주제가 정해진 뒤 전체 흐름이 되는지 먼저 시험한 초기 버전을 팀에 공유</td></tr>
<tr><th align="left">주요 결과</th><td>실제 영상에서 거의 다 비정상으로 잘못 판정하던 것을 고쳐, 정상 판정 비율 <b>0.5% → 16.3%</b> (WHO 기준 4% 이상 범위로)<br>운동성 예측 오차 <b>6.90%p</b> — 기획 때 세운 목표(7.0%p 이하) 달성<br>KKITS 2026 학술대회 논문 발표 (<b>제1저자</b>) · 설계교과목 성과전시회 <b>우수상</b> (2026-1)</td></tr>
</table>

<p align="center">
<a href="#1-왜-만들었나">왜 만들었나</a> ·
<a href="#2-무엇을-하나">무엇을 하나</a> ·
<a href="#3-어떻게-만들었나">어떻게 만들었나</a> ·
<a href="#4-결과와-한계">결과와 한계</a> ·
<a href="#5-리뷰">리뷰</a> ·
<a href="#실행-방법">실행 방법</a>
</p>

## 1. 왜 만들었나

정자 판독은 대부분 검사자가 현미경 영상을 눈으로 보며 기록합니다. 숙련도에 따라 결과가 달라지고 시간이 오래 걸립니다.

자동 분석 장비(CASA)도 있지만 **값이 3~4만 달러로 비싸고, 형태와 운동성을 같은 정자 기준으로 함께 보여 주지 않습니다.**

| 문제 | 해결 방향 |
|---|---|
| 결과가 검사자마다 다름 | 정자를 찾아 따라가며 속도 · 경로로 **운동성을 숫자로** 예측 |
| 형태 · 운동성을 따로 봄 | **같은 정자**의 운동성과 형태(머리 · 첨체 · 공포 · 꼬리)를 함께 분석 |
| 비싼 장비 · 전문 인력 | 일반 현미경 **영상만 올리면 웹에서** 결과 리포트 |

## 2. 무엇을 하나

| 단계 | 하는 일 | 기술 | 담당 |
|---|---|---|:---:|
| 탐지 · 추적 | 영상에서 정자를 찾고 같은 정자를 계속 따라감 | YOLO11 · ByteTrack | 팀 |
| 운동성 분석 | 움직인 경로와 속도로 운동성(%) 예측 | Ridge + RandomForest | 팀 |
| **형태 분석** | 정자 사진으로 4부위 정상 여부 분류 | EfficientNet-B3 | **나** |
| **통합** | 정자마다 운동성 등급 · 형태 판정을 같은 추적 번호로 묶어 종합 평가 | Python | **나 · 팀 (공동)** |
| 웹 서버 · 화면 | 영상을 올리면 분석해 결과 리포트를 보여 줌 | Flask | 팀 |

<p align="center"><img src="docs/readme/demo_wide.gif" width="760" alt="현미경 영상을 올리면 다섯 단계 분석이 진행되고, 최종 판정과 원본 · AI 추론 영상, 운동성 결과가 나오는 시연"></p>

<p align="center"><b>영상을 올리면 다섯 단계 분석 뒤 결과가 나옵니다 (3배속)</b><br>최종 판정 · 정자 수 · 신뢰도 → 원본 영상과 AI 추론 영상 → 운동성 결과</p>

<sub>더 보기: [자세한 리포트 화면](docs/readme/screen_report.png)(운동성 · CASA 지표 · 형태 · 정자별 종합) · [해설이 들어간 전체 시연 영상](docs/images/demo.mp4)(1분 48초)</sub>

## 3. 어떻게 만들었나

```mermaid
flowchart LR
    A[현미경 영상<br/>업로드] --> B[영상 정규화<br/>640×480 · 50fps]
    B --> C[탐지 · 추적<br/>YOLO11 · ByteTrack]
    C --> D[운동성 분석<br/>Ridge + RF]
    C --> E[형태 분석<br/>EfficientNet-B3]
    D --> F[통합<br/>같은 추적 번호로 묶기]
    E --> F
    F --> G[WHO 기준 판정<br/>결과 리포트 · Flask]
    classDef mine fill:#FFFFFF,stroke:#C8322B,stroke-width:3px,color:#C8322B
    classDef shared fill:#FFFFFF,stroke:#C8322B,stroke-width:2px,stroke-dasharray:5 3,color:#2B3038
    class E mine
    class F shared
```

<sub>빨간 굵은 테두리 = 내가 맡은 부분, 빨간 점선 = 팀원과 공동</sub>

### 내가 맡은 형태 분석

- **모델 학습**: 공개 정자 사진(MHSMA 1,540장)으로 머리 · 첨체 · 공포 · 꼬리 4부위 판정 모델을 학습했습니다.
- **속도 개선**: 한 장씩 판정하던 것을 128장씩 묶어 판정해 **53.6초 → 1.3초**로 줄였습니다.
- **통합(공동)**: 정자마다 운동성 등급과 형태 판정을 만들고, 팀원과 같은 추적 번호끼리 묶어 정자별 종합 평가로 이었습니다.

### 가장 크게 고민한 문제: 실제 영상에서 거의 다 비정상으로 나옴

<img src="docs/readme/domain_gap.png" width="100%" alt="모델이 배운 깨끗한 정자 사진과 실제 현미경 영상 속 정자는 다르게 생겼고, 그래서 학습 사진에 흐림 · 노이즈 · 낮은 해상도를 입혀 다시 학습했다는 그림">

<sub>사진: KKITS 2026 논문(제1저자) 그림 2에서 발췌 · 원본 데이터 MHSMA(Javadi & Mirroshandel, 2019), VISEM-Tracking(Thambawita 외, 2023)</sub>

<table>
<tr><th width="110" align="left">문제</th><td>깨끗한 사진으로 배운 모델이 실제 현미경 영상에서는 <b>0.5%만 정상</b>으로 판정했습니다 (WHO 정상 기준은 4% 이상)</td></tr>
<tr><th align="left">해결</th><td>다섯 가지 방법을 견줘 <b>학습 사진을 실제 영상 화질로 바꿔 학습</b>하는 방법을 골랐습니다 → <b>16.3%</b><br>28.4%가 나온 방법도 있었지만 분석이 11배 느려져 뺐습니다</td></tr>
<tr><th align="left">이후</th><td>이 과정을 정리해 KKITS 2026 학술대회에서 제1저자 논문으로 발표했습니다</td></tr>
</table>

## 4. 결과와 한계

<img src="docs/readme/results.png" width="100%" alt="실제 영상 정상 판정 비율 0.5%에서 16.3%로, 운동성 예측 오차 6.90%p로 목표 달성, 형태 분석 시간 53.6초에서 1.3초로">

| 항목 | 지표 | 결과 | 기획 때 세운 목표 |
|---|---|:---:|:---:|
| 운동성 | 예측 오차(MAE) | **6.90%p** | 7.0%p 이하 ✅ |
| 정자 탐지 | mAP@50 | **0.677** | 0.65 이상 ✅ |
| 형태 | 부위별 평균 AUC | **0.727** | 0.72 이상 ✅ |

<sub>데이터: VISEM-Tracking · VISEM(현미경 영상 105편) · MHSMA(정자 사진 1,540장), 모두 공개 데이터</sub>

> [!WARNING]
> **한계** — 형태 수치는 학습 사진과 실제 영상의 차이 때문에 운동성보다 신뢰도가 낮아 참고용으로 표시합니다. 정자 수가 적거나 흐린 영상은 오차가 커질 수 있어, 신뢰도 점수가 60점 미만이면 재촬영을 권합니다.

## 5. 리뷰

정자별 운동성 등급과 형태 판정을 만들어 팀원과 추적 번호로 묶으며, **여러 모델을 하나의 분석으로 잇는 통합 역량**을 키웠습니다. 진단을 대신할 수는 없지만 WHO 기준에 근거하면 일반인과 의료진 모두의 참고 도구가 될 수 있음을 느꼈습니다.

**다시 한다면** 모델을 고르기 전에 실제 영상으로 먼저 시험해, 학습 사진과의 차이부터 확인하겠습니다.

## 실행 방법

```bash
git clone https://github.com/MoriochoRadio/seed-project.git
cd seed-project
conda create -n seed python=3.10 && conda activate seed
pip install -r requirements.txt     # PyTorch는 환경에 맞게 따로 설치
python setup_models.py              # YOLO11 가중치 받기 (GDRIVE_* 환경변수 필요)
python app.py                       # http://localhost:8080
```

## 더 보기

| 문서 | 내용 |
|---|---|
| [발표 구성 전체](docs/발표_구성.md) | 최종 발표 순서 그대로 정리한 자세한 설명 (문제 인식 · Actor · Use Case · 산출물 21종 · 참고문헌 · 기술 선택 Q&A) |
| [성능 평가 상세](docs/performance.md) | 모델 버전별 비교 · 교차검증 · 도메인 적응 실험 |
| [시스템 설계](docs/architecture.md) | 모듈별 입출력 · 4계층 구조 |
| [최종 발표 자료 · 산출물](deliverables/) | 발표 PPT · 설계서 · MS Project |
| [sperm-ai](https://github.com/MoriochoRadio/sperm-ai) | 팀 프로젝트 전에 혼자 해 본 초기 연구 |

## 팀 T.O.P

| 역할 | 이름 | 개발 파트 |
|---|---|---|
| PM | 김민지 | 운동성 분석 모델 |
| CM | 지승현 | 데이터 수집 · 전처리 |
| QA | 서현준 | 정자 탐지 모델 |
| **ENG1** | **김태경** | **형태 분석 모델 · 모듈 통합(공동)** |
| ENG2 | 김혜현 | 웹페이지(업로드 · 결과 리포트 화면) · 모듈 통합(공동) · 분석 영상 표시 · 배포 |

<sub>지도교수 송기원 · 건양대학교 의료IT공학과 2026-1 융합캡스톤디자인 I · MIT License</sub>
