# AI-Driven 3D CAD Substructuring & SpaceClaim Auto-Annotation (v2)
> 부산대학교 기계공학부 학생자율연구(SDL, ANSYS SpaceClaim 자동화)에서 출발한, 이름 없이 손상된 복잡한 3D CAD 어셈블리를 **모양·크기 기반 AI(D2 Shape Distribution + 표면 법선 + 주 관성축 정렬)**로 자동 구분하고 **소제목·공학 주석·실시간 SpaceClaim 브릿지 스크립트·로컬 3D 시뮬레이터**까지 생성하는 Python 시스템

![v1 vs v2 Complex CAD Unsupervised Ablation](./docs/v1_vs_v2_ablation.png)

## 1. Overview (프로젝트 개요)
- **기간:** 2026.12 *(원본 연구: 2026.05 SDL 학생자율연구)*
- **역할:** 주 관성축 기반 회전 불변 3D 기하 피처 및 D2/법선 v2 엔진 설계, 2단계 비지도(모양→크기) 군집화·자동 주석 구현, ANSYS SpaceClaim IronPython 실시간 브릿지 스크립트 및 로컬 인터랙티브 시뮬레이터 개발
- **핵심 기술:** `Python 3.11` `Trimesh` `Shapely` `Scikit-learn` `NumPy` `SciPy` `Matplotlib` `Pytest` `ANSYS SpaceClaim API (V23)`
- **해결하려는 문제:** 기존 ANSYS SpaceClaim 스크립트(`A_Substructuring`)는 이름 문자열(`bname.Split()[0].startswith(...)`)에만 의존하여, 이름이 손실되거나(`CAD_Body_0001`, `Imported_Geo_0042`) 면이 일부 깨진(Non-watertight) 복잡한 산업용 CAD 어셈블리(기어, 플랜지, 엘보 파이프, T밸브, U브래킷, 와셔 등)를 정리할 수 없었습니다. 본 프로젝트는 **정답 라벨 없이도 모양과 크기별로 자동 군집화하고 공학적 소제목·주석을 부여하며, SpaceClaim 내부에서 원클릭 실시간 정렬(및 저사양 PC용 로컬 시뮬레이션)을 제공**합니다.

## 2. System Architecture & Pipeline
- **범용 CAD 입력 (`src/cad_importer.py`):** 임의 폴더의 `.stl/.obj/.ply` 파일 또는 여러 부품이 합쳐진 단일 멀티바디 `.stl`을 자동 분리합니다. 또한 6종 산업 부품(`Washer`, `Flange`, `U_Bracket`, `Elbow_Pipe`, `Spur_Gear`, `T_Valve`)에 15%의 Non-watertight 손상을 섞은 실전 테스트셋 생성을 지원합니다.
- **v2 30차원 강건 기하 피처 (`src/geometry_features.py`):**
  1. 주 관성축 정렬(`principal_inertia_transform`) 기반 회전 불변 치수 비율 (손상 메쉬는 Surface PCA 자동 폴백)
  2. `Solidity`, `Sphericity`, 주 관성모멘트 비율, `Euler Number` (관통 홀 및 멀티쉘 위상 판별)
  3. **D2 Shape Distribution** (표면 점쌍 거리 16구간 히스토그램 → PCA 3축 압축)
  4. **Surface Normal Descriptors** (주축 평면도 `axial_planarity`, 곡면 모서리 비율 `curved_edge_ratio`, 직각/치형 모서리 비율 `sharp_edge_ratio`)
- **2단계 비지도 군집화 & SpaceClaim 연동 (`src/unsupervised_annotator.py`, `src/spaceclaim_simulator.py`, `spaceclaim/run_ai_substructuring_bridge.py`):**
  - **Stage 1 (모양 군집화)** → **Stage 2 (크기 세분화 `Small/Medium/Large`)** → **자동 소제목·주석 생성**
  - **연구실 PC:** SpaceClaim에서 `spaceclaim/run_ai_substructuring_bridge.py` 실행 시 외부 Python AI를 자동 호출해 실시간 트리 정렬
  - **일반 노트북:** `outputs/spaceclaim_sim_viewer.html`에서 SpaceClaim 구조 트리 애니메이션·3D 부품 회전·API 콘솔 로그를 실시간 시뮬레이션

![Complex CAD Unsupervised Shape & Size Clustering](./docs/complex_clustering_overview.png)

| 모듈 | 역할 및 핵심 알고리즘 | 검증 결과 |
| :--- | :--- | :--- |
| `main.py` | 원클릭 CLI 진입점 (`--mode complex/basic`, `--input <path>`) | v1 vs v2 비교 + 로컬 시뮬레이터 생성 |
| `src/cad_importer.py` | 6종 복잡 산업 부품(15% 손상) 생성 & 멀티바디 STL 자동 분리 | 150개 복잡 메쉬 & 멀티바디 분리 통과 |
| `src/geometry_features.py` | v1(10D) + v2(30D: D2 + 법선 + Non-watertight 복구) 피처 엔진 | 깨진 메쉬 NaN/크래시 0건 |
| `src/unsupervised_annotator.py` | 블록 정규화 기반 모양→크기 2단계 군집화 + 공학 소제목·주석 | 복잡 CAD **Purity 96.0% / ARI 84.1%** |
| `src/spaceclaim_simulator.py` | SpaceClaim 브릿지 백엔드 + 오프라인 HTML 로컬 시뮬레이터 | 실시간 구조 트리 애니메이션 & 3D 뷰어 |
| `spaceclaim/run_ai_substructuring_bridge.py` | ANSYS SpaceClaim V23/V252 원클릭 IronPython 브릿지 스크립트 | 연구실 SpaceClaim 즉시 실행 가능 |

## 3. Troubleshooting (문제 해결 과정) ⭐
- **문제 1: 16구간 D2 히스토그램을 그대로 `StandardScaler`에 넣었을 때 v2 군집화가 2개로 붕괴한 문제 (차원의 저주)**
  - **원인:** 16개 D2 구간 중 0이 많은 꼬리 구간(bin)이 `StandardScaler`로 분산 1.0까지 증폭되면서 노이즈가 유클리드 거리를 지배해, v2 초기 실험에서 `ARI 13.9% / Purity 33.3% (k=2)`로 오히려 v1(`ARI 76.9% / Purity 90.0%`)보다 크게 하락함.
  - **해결:** ① 16구간 D2 히스토그램을 상위 3개 주성분(`PCA(3)`)으로 압축, ② 얇은 와셔의 극단적 종횡비(`50:1`)를 `log1p(OBB)`로 완화, ③ 플랜지 4홀/6홀의 오일러 수 차이를 `sign(χ)·log1p(|χ|)`로 압축한 뒤 블록별 가중 정규화 적용.
  - **결과:** 복잡 산업 CAD(150개, 15% 손상 메쉬 포함)에서 **ARI `13.9% → 84.1%`**, **Purity `33.3% → 96.0%`**로 개선되며 v1(`ARI 76.9%`, `Purity 90.0%`)을 모든 지표에서 상회함.
- **문제 2: 3D 회전된 파이프·너트의 `bounding_box_oriented.extents` 치수 왜곡**
  - **원인:** `trimesh`의 `bounding_box_oriented.extents`가 로컬 박스 변 길이가 아닌 월드 좌표축 투영(AABB) 길이를 반환해 회전 시 파이프 직경(`21mm`)이 `90~150mm`로 부풀고 6개 부품이 9개 그룹으로 과분할됨.
  - **해결:** 강체 동역학의 **주 관성축 변환(`principal_inertia_transform`)**으로 정렬 후 치수 추출(손상 메쉬는 Surface PCA 폴백).
  - **결과:** 기본 6종 어셈블리에서 Silhouette **`0.5173 → 0.6715`**, 자동 발견 그룹 **`9개 → 정확한 6개(순도 100%)`** 달성.
- **문제 3: 저사양 PC에서 무거운 ANSYS SpaceClaim을 띄우기 어려운 개발·검증 환경 제약**
  - **원인:** IronPython 내장 엔진 제약으로 외부 AI 라이브러리를 직접 임포트할 수 없고, 노트북 사양상 대형 `.scdoc` 구동이 부담됨.
  - **해결:** SpaceClaim용 실제 `.NET Process` 브릿지 스크립트(`spaceclaim/run_ai_substructuring_bridge.py`)와 동일한 JSON 계약을 사용하는 **오프라인 SpaceClaim 로컬 시뮬레이터(`outputs/spaceclaim_sim_viewer.html`)**를 분리 구현함.

## 4. Results & Demo
- **전체 자동화 테스트 (`pytest`):** **`9 passed in 21.05s`** (경고 0건)
- **복잡 산업용 CAD(150개, 15% Non-watertight 손상) 비지도 군집화 v1 vs v2 Ablation:**
  - **v1 (10 Base Features):** ARI `76.9%` | Purity `90.0%` | Silhouette `56.7%`
  - **v2 (30 Features: +D2 PCA +Normals +Hole Repair):** **ARI `84.1%` (+7.2%p)** | **Purity `96.0%` (+6.0%p)** | **Silhouette `56.9%`**
- **기본 6종 CAD(240개, 이름 오염 85%):**
  - 지도 분류 정확도: Rule-based `15.0%` → **AI `100.0%`** (Macro-F1 `1.0000`)
  - 비지도 군집화: **6개 모양 그룹 완벽 발견** (Silhouette `0.6715`) → 12개 크기 소제목 자동 생성

| Basic 6-Class Annotated Gallery | Supervised Baseline vs AI |
| :---: | :---: |
| ![Annotated CAD Gallery](./docs/annotated_cad_gallery.png) | ![Baseline vs AI](./docs/baseline_vs_ai.png) |

<details>
<summary>빠른 실행 & SpaceClaim 로컬 시뮬레이터 열기 (Quick Start)</summary>

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 1) 전체 9개 테스트 실행
.\.venv\Scripts\python.exe -m pytest -v

# 2) 복잡 산업용 CAD v2 분석 + v1/v2 비교 + SpaceClaim 로컬 시뮬레이터 생성
.\.venv\Scripts\python.exe main.py

# 3) 원하는 새 CAD 폴더(또는 멀티바디 .stl 파일)로 실행할 때
.\.venv\Scripts\python.exe main.py --input "C:\path\to\your\cad_folder"

# 4) 브라우저에서 실시간 SpaceClaim 로컬 시뮬레이터 열기
start "outputs\spaceclaim_sim_viewer.html"
```
</details>

## 5. Repository Structure
```text
├── main.py                                      # CLI 메인 진입점 (--mode complex/basic, --input)
├── spaceclaim/
│   └── run_ai_substructuring_bridge.py          # ANSYS SpaceClaim V23/V252 실시간 AI 브릿지 스크립트
├── src/
│   ├── cad_generator.py                         # 기본 6종 파라메트릭 3D CAD(.stl) 생성기
│   ├── cad_importer.py                          # 복잡 6종 산업 CAD 생성기 & 범용 멀티바디 임포터
│   ├── geometry_features.py                     # v1(10D) & v2(30D: D2 + 법선 + 손상 복구) 피처 엔진
│   ├── train_classifier.py                      # Rule-based vs AI 지도 학습·평가
│   ├── substructure_exporter.py                 # 지도 분류 기반 SpaceClaim 스크립트 생성기
│   ├── unsupervised_annotator.py                # 2단계(모양→크기) 비지도 군집화 & 자동 소제목·주석
│   └── spaceclaim_simulator.py                  # SpaceClaim 브릿지 백엔드, Ablation & 로컬 HTML 시뮬레이터
├── tests/
│   ├── test_challenges.py                       # 기하 피처·지도 학습·SpaceClaim 테스트
│   ├── test_annotator.py                        # 기본 비지도 군집화 통합 테스트
│   └── test_v2_simulator.py                     # v2 손상 메쉬·멀티바디 분리·시뮬레이터·Ablation 테스트
├── docs/
│   ├── v1_vs_v2_ablation.png                    # 복잡 CAD v1 vs v2 성능 비교 그래프
│   ├── complex_clustering_overview.png          # 복잡 CAD 모양 PCA & 크기 세분화 그래프
│   ├── complex_annotated_gallery.png            # 복잡 CAD 3D 자동 주석 갤러리
│   ├── annotated_cad_gallery.png                # 기본 6종 3D 자동 주석 갤러리
│   ├── clustering_overview.png                  # 기본 6종 군집화 그래프
│   ├── cad_samples.png                          # 기본 6종 형상 갤러리
│   ├── baseline_vs_ai.png                       # Rule-based vs AI 정확도 비교
│   ├── confusion_matrix.png                     # 혼동 행렬
│   └── feature_importance.png                   # 피처 중요도
├── requirements.txt
└── README.md
```
