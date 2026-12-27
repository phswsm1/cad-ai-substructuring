# AI-Driven 3D CAD Substructuring & Auto-Annotation
> 부산대학교 기계공학부 학생자율연구(SDL, ANSYS SpaceClaim 자동화)에서 출발한, 이름 없이 손상된 3D CAD 어셈블리를 **모양·크기 기반 AI(지도 분류 + 비지도 군집화)**로 자동 구분하고 소제목·주석·SpaceClaim 스크립트까지 생성하는 Python 시스템

![Unsupervised CAD Auto-Grouping & Engineering Annotations](./docs/annotated_cad_gallery.png)

## 1. Overview (프로젝트 개요)
- **기간:** 2026.12 *(원본 연구: 2026.05 SDL 학생자율연구)*
- **역할:** 주 관성축 기반 회전 불변 3D 기하 피처 설계, 지도 분류 및 2단계 비지도(모양→크기) 군집화 구현, 자동 소제목·주석·SpaceClaim 스크립트·인터랙티브 3D HTML 뷰어 제작
- **핵심 기술:** `Python 3.11` `Trimesh` `Shapely` `Scikit-learn` `NumPy` `SciPy` `Matplotlib` `Pytest` `ANSYS SpaceClaim API`
- **해결하려는 문제:** 기존 ANSYS SpaceClaim 자동화 스크립트(`A_Substructuring`)는 `bname.Split()[0].startswith('Bracket')`처럼 부품 **이름 규칙**에만 의존해 이름이 손실된 CAD 파일(`Solid_0001`, `Imported_0024` 등)을 정리할 수 없었습니다. 이를 해결하기 위해 **① 지도 학습 기반 부품 자동 분류**와 **② 정답 라벨이 전혀 없어도 모양과 크기별로 자동 그룹핑하고 소제목·공학 주석을 달아주는 비지도 시스템**을 구현했습니다.

## 2. System Architecture & Pipeline
- **데이터 생성 (`src/cad_generator.py`):** `Trimesh` + `Shapely`로 6종 기계 부품(`Bolt`, `Nut`, `Pipe`, `Bracket`, `Frame`, `Tank`)의 Watertight STL 메쉬 240개를 생성하고, 무작위 3D 회전 및 85%의 오염된 파일명을 부여합니다.
- **회전 불변 피처 추출 (`src/geometry_features.py`):** 강체 동역학의 **주 관성축 좌표 변환(`principal_inertia_transform`)**으로 정렬한 치수 비율, `Solidity`, `Sphericity`, 주 관성모멘트 비율, `Euler Number` 등 10차원 피처를 추출합니다.
- **2단계 비지도 군집화 & 자동 주석 (`src/unsupervised_annotator.py`):**
  1. **Stage 1 (모양 군집화):** 크기 변수를 제외한 8차원 모양·위상 피처만으로 계층적 군집화(`AgglomerativeClustering`) 수행 (Silhouette Score로 최적 그룹 수 자동 탐색)
  2. **Stage 2 (크기 세분화):** 각 모양 그룹 내부에서 주축 최대 길이(`d_max`)와 체적(`log10 Volume`)으로 `Small / Medium / Large` 자동 세분화
  3. **자동 소제목·주석 및 출력:** 평균 치수(`L × W × H mm`), 개수, 위상 지표를 조합해 소제목·BOM 리포트(`cad_bom_report.md`), SpaceClaim V23 스크립트(`annotated_spaceclaim_script.py`), 오프라인 3D HTML 뷰어(`cad_cluster_viewer.html`)를 자동 생성

![Unsupervised Shape & Size Clustering Overview](./docs/clustering_overview.png)

| 모듈 | 역할 및 핵심 알고리즘 | 검증 결과 |
| :--- | :--- | :--- |
| `main.py` | 원클릭 실행 진입점 (비지도 군집화 + 3D 뷰어 생성) | 240개 부품 12개 소제목 자동 생성 |
| `src/cad_generator.py` | 6종 파라메트릭 3D STL 생성 (무작위 회전·이름 오염) | Watertight 메쉬 240개 생성 |
| `src/geometry_features.py` | 주 관성축 정렬 OBB, `Solidity`, `Sphericity`, `Euler Number` | `pytest` 기하 검증 통과 |
| `src/train_classifier.py` | Rule-based Baseline vs `RandomForest(150)` 지도 학습 비교 | 테스트 정확도 **100.0%** (Baseline `15.0%`) |
| `src/unsupervised_annotator.py` | 모양(1차)→크기(2차) 비지도 군집화 + 자동 주석 + HTML 3D 뷰어 | **6개 모양 그룹 완벽 발견** (Silhouette `0.6715`) |
| `src/substructure_exporter.py` | 지도 분류 결과 기반 ANSYS SpaceClaim V23 스크립트 생성 | 240개 바디 그룹화 스크립트 출력 |

## 3. Troubleshooting (문제 해결 과정) ⭐
- **문제 1: 3D 회전된 파이프·너트의 OBB 치수가 부풀어 올라 6개 부품이 9개 그룹으로 쪼개진 문제**
  - **원인:** `trimesh`의 `mesh.bounding_box_oriented.extents`가 회전된 박스 자체의 로컬 변 길이가 아니라 월드 좌표축(AABB) 기준 투영 크기를 반환해, 회전 각도에 따라 파이프 직경(`21mm`)이 `90~150mm`로 왜곡되고 `OBB` 피처 중요도도 `0.0069` 이하로 무력화됨.
  - **해결:** 강체 동역학의 **주 관성축 변환(`mesh.principal_inertia_transform`)**으로 메쉬를 고유 관성 좌표계에 정렬한 뒤 치수(`get_principal_extents`)를 측정하도록 교체함.
  - **결과:** 비지도 군집화의 **Silhouette Score가 `0.5173 → 0.6715`로 대폭 상승**하고, 자동 발견 모양 그룹 수가 `9개(과분할) → 정확한 6개(각 40개, 순도 100%)`로 교정됨. 지도 모델에서도 `obb_ratio` 중요도가 `0.0069 → 0.1180`(Top 3)로 회복됨.
- **문제 2: 크기가 비슷한 `Bolt`, `Nut`, `Bracket`의 형상 혼동**
  - **원인:** 단순 크기나 종횡비만으로는 관통 홀 유무와 오목(L자) 구조를 완전히 구분하기 어려움.
  - **해결:** 볼록 껍질 대비 체적 비율(`Solidity`), 구형도(`Sphericity`), 위상 불변량(`Euler Number = 2 - 2g`)을 결합함. (`Nut/Pipe/Frame`은 `Euler=0`, `Bracket/Tank`는 `2`, `Bolt`는 `4`)
  - **결과:** 라벨 없는 비지도 군집화에서도 6종 형상이 겹침 없이 분리되고, `Compact Hollow Ring`, `Elongated Hollow Tube` 등 공학적 소제목 자동 부여에 성공함.
- **문제 3: Windows/헤드리스 환경에서 `matplotlib` Tkinter 에러 발생**
  - **원인:** `pytest` 및 백그라운드 실행 시 기본 GUI 백엔드(`TkAgg`)가 `init.tcl`을 찾지 못해 `TclError` 발생.
  - **해결:** `matplotlib.use("Agg")` 비대화형 백엔드를 명시해 모든 환경에서 안정적으로 고해상도 PNG를 저장하도록 수정함.

## 4. Results & Demo
- **지도 학습 정량 성과 (테스트셋 60개, 이름 오염률 85%):**
  - Rule-based Baseline (SDL 기존 방식): **`15.0%`** → AI Geometry Model: **`100.0%`** (Macro-F1 `1.0000`)
- **비지도 군집화 & 자동 주석 성과 (240개 전체, 정답 라벨 0개 사용):**
  - 자동 발견 모양 그룹: **`6개`** (6종 부품 각 40개씩 완벽 분리, Silhouette **`0.6715`**)
  - 크기 세분화 소제목: **`12개`** (`Small / Large` 자동 분할, 평균 `L × W × H mm` 및 `Euler/Solidity` 주석 생성)
  - 전체 자동화 테스트 (`pytest`): **`6 passed in 27.96s`**

| Baseline vs AI Accuracy | Confusion Matrix | Feature Importance |
| :---: | :---: | :---: |
| ![Baseline vs AI](./docs/baseline_vs_ai.png) | ![Confusion Matrix](./docs/confusion_matrix.png) | ![Feature Importance](./docs/feature_importance.png) |

<details>
<summary>빠른 실행 & 인터랙티브 3D 뷰어 열기 (Quick Start)</summary>

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 1) 전체 테스트 실행
.\.venv\Scripts\python.exe -m pytest -v

# 2) 비지도 모양·크기 군집화 + 자동 소제목·주석 + 3D HTML 뷰어 생성
.\.venv\Scripts\python.exe main.py

# 3) 브라우저에서 인터랙티브 3D 뷰어 열기
start "outputs\cad_cluster_viewer.html"
```
</details>

## 5. Repository Structure
```text
├── main.py                           # 원클릭 실행 진입점 (비지도 군집화 + 3D 뷰어 생성)
├── src/
│   ├── cad_generator.py              # 6종 파라메트릭 3D CAD(.stl) 데이터셋 생성기
│   ├── geometry_features.py          # 주 관성축 정렬 기반 10차원 기하학·위상 피처 추출
│   ├── train_classifier.py           # Rule-based vs AI 지도 학습·평가 및 시각화
│   ├── substructure_exporter.py      # 지도 분류 결과 기반 SpaceClaim V23 스크립트 생성
│   └── unsupervised_annotator.py     # 모양→크기 2단계 비지도 군집화, 자동 주석 및 3D HTML 뷰어
├── tests/
│   ├── test_challenges.py            # 기하 피처·지도 학습·SpaceClaim 테스트
│   └── test_annotator.py             # 비지도 군집화 및 자동 주석 통합 테스트
├── docs/
│   ├── annotated_cad_gallery.png     # 12개 자동 소제목·주석 3D 부품 갤러리
│   ├── clustering_overview.png       # Stage 1(모양 PCA) & Stage 2(크기 세분화) 시각화
│   ├── cad_samples.png               # 6종 원본 부품 3D 형상 갤러리
│   ├── baseline_vs_ai.png            # Rule-based vs AI 정확도 비교
│   ├── confusion_matrix.png          # 혼동 행렬
│   └── feature_importance.png        # 주 관성축 반영 피처 중요도
├── requirements.txt
└── README.md
```
