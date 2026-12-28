# AI-Driven 3D CAD Assembly Disassembler & Auto-Annotation (v3)
> 부산대학교 기계공학부 학생자율연구(SDL, ANSYS SpaceClaim 자동화)에서 출발한, **단일 조립체(`.step`/`.stp`) 어셈블리를 개별 무손실 `.step` 파트 파일로 자동 분해**하고, **모양·크기 기반 비지도 AI로 소제목 폴더·공학 주석·BOM·SpaceClaim 시뮬레이터까지 자동 생성**하는 Python 시스템

![BEFORE vs AFTER: Single .STEP Assembly Auto-Disassembly & AI Grouping](./docs/step_disassembly_result.png)

## 1. Overview (프로젝트 개요)
- **기간:** 2026.12 *(원본 연구: 2026.05 SDL 학생자율연구)*
- **역할:** OpenCASCADE(`.step`) 어셈블리 자동 분해기 구현, 주 관성축·D2·표면 법선 기반 v2 기하 피처 엔진 설계, 2단계 비지도(모양→크기) 군집화·소제목 폴더 자동 정리기·SpaceClaim 브릿지 및 로컬 3D 시뮬레이터 개발
- **핵심 기술:** `Python 3.11` `CadQuery (OpenCASCADE OCP)` `Trimesh` `Shapely` `Scikit-learn` `NumPy` `SciPy` `Matplotlib` `Pytest` `ANSYS SpaceClaim API`
- **해결하려는 문제:** 현업/연구실에서 전달받는 대형 CAD 파일은 수많은 부품이 하나로 조립된 어셈블리(`.step`, `.scdoc`)이며 부품 이름이 누락·오염되어 있는 경우가 많습니다. 본 시스템은 **① 단일 `.step` 어셈블리에서 모든 3D Solid를 무손실 개별 `.step` 파일(Creo에서 바로 `.prt`로 열기 가능)로 자동 끊어내고**, **② 라벨 없이 모양과 크기별로 자동 군집화한 뒤**, **③ 공학적 소제목 폴더별로 개별 파트 파일과 주석(`_ANNOTATION.txt`, `DISASSEMBLY_BOM.md`)을 정리**합니다.

## 2. System Architecture & Pipeline
- **Stage 0 — `.step` 어셈블리 자동 분해 (`src/step_disassembler.py`):** OpenCASCADE(`CadQuery`)로 단일 `.step`/`.stp` 어셈블리를 열어 모든 B-Rep Solid를 추출하고, 각 부품을 **무손실 개별 `.step` 파일**과 **분석용 `.stl` 메쉬**로 자동 분리합니다.
- **Stage 1~2 — v2 30차원 강건 기하 AI 엔진 (`src/geometry_features.py`, `src/unsupervised_annotator.py`):**
  - 주 관성축 정렬(`principal_inertia_transform`) 기반 회전 불변 OBB(`log1p` 압축) + `Solidity` + `Sphericity` + `Euler Number`(부호 로그 압축) + **D2 Shape Distribution (PCA 3축)** + **표면 법선 평면도/곡률** + Non-watertight 손상 메쉬 자동 복구
  - 크기 변수를 배제한 **1차 모양 군집화** → 각 그룹 내부 `d_max`/`Volume` 기반 **2차 크기 세분화(`Small / Medium / Large`)**
- **Stage 3 — 소제목 폴더 자동 정리 & 시뮬레이터 (`src/step_disassembler.py`, `src/spaceclaim_simulator.py`):**
  - `outputs/disassembled_parts/<GroupCode>_<Shape>_<Size>_<N>pcs/` 폴더를 자동 생성하고 개별 `.step` 파트 파일과 `_ANNOTATION.txt` 주석, `DISASSEMBLY_BOM.md`, SpaceClaim 브릿지 스크립트, 오프라인 3D 시뮬레이터(`spaceclaim_sim_viewer.html`)를 출력합니다.

![v1 vs v2 Complex CAD Unsupervised Ablation](./docs/v1_vs_v2_ablation.png)

| 모듈 | 역할 및 핵심 알고리즘 | 검증 결과 |
| :--- | :--- | :--- |
| `main.py` | 원클릭 CLI 진입점 (`--mode step/complex/basic`, `--input <file.step>`) | `.step` 입력 자동 감지 및 전체 실행 |
| `src/step_disassembler.py` | OpenCASCADE 기반 단일 `.step` 분해 → 소제목별 개별 `.step` 폴더 정리 | **32개 B-Rep Solid 1:1 무손실 분리** (Sil `0.8588`) |
| `src/cad_importer.py` | 복잡 6종 산업 부품(15% 손상) 생성 & 멀티바디 STL 자동 분리 | 150개 손상 메쉬 & 멀티바디 분리 통과 |
| `src/geometry_features.py` | v1(10D) + v2(30D: D2 + 법선 + Non-watertight 복구) 피처 엔진 | 깨진 메쉬 NaN/크래시 0건 |
| `src/unsupervised_annotator.py` | 블록 정규화 기반 모양→크기 2단계 비지도 군집화 & 공학 소제목 생성 | 복잡 CAD **Purity 96.0% / ARI 84.1%** |
| `src/spaceclaim_simulator.py` | SpaceClaim 브릿지 백엔드 + 오프라인 HTML 로컬 시뮬레이터 | 실시간 구조 트리 애니메이션 & 3D 뷰어 |
| `spaceclaim/run_ai_substructuring_bridge.py` | ANSYS SpaceClaim V23/V252 원클릭 IronPython 브릿지 스크립트 | 연구실 SpaceClaim 즉시 실행 가능 |

## 3. Troubleshooting (문제 해결 과정) ⭐
- **문제 1: 16구간 D2 히스토그램을 그대로 `StandardScaler`에 넣었을 때 v2 군집화가 2개로 붕괴한 문제 (차원의 저주)**
  - **원인:** 0이 많은 D2 꼬리 구간이 `StandardScaler`로 분산 1.0까지 증폭되어 노이즈가 거리를 지배함 (`ARI 13.9% / Purity 33.3%`).
  - **해결:** D2 16구간을 `PCA(3)`으로 압축하고, `log1p(OBB)` 및 `sign(χ)·log1p(|χ|)` 블록 가중 정규화를 적용.
  - **결과:** 복잡 산업 CAD(150개, 15% 손상 메쉬 포함)에서 **ARI `13.9% → 84.1%`**, **Purity `33.3% → 96.0%`**로 개선되어 v1(`ARI 76.9%`, `Purity 90.0%`)을 상회함.
- **문제 2: 3D 회전된 부품의 `bounding_box_oriented.extents` 치수 왜곡**
  - **원인:** `trimesh`의 `bounding_box_oriented.extents`가 회전된 박스 로컬 길이가 아닌 월드 좌표축(AABB) 투영 크기를 반환해 파이프 직경이 `21mm → 150mm`로 부풀고 과분할됨.
  - **해결:** 강체 동역학의 **주 관성축 정렬(`principal_inertia_transform`)**로 교체(손상 메쉬는 Surface PCA 폴백).
  - **결과:** 기본 6종 어셈블리 Silhouette **`0.5173 → 0.6715`**, 자동 발견 그룹 **`9개 → 정확한 6개(순도 100%)`** 달성.
- **문제 3: 단일 B-Rep `.step` 솔리드에서 와셔 vs 프레임, 결합 볼트의 의미 라벨링 오분류**
  - **원인:** 실제 B-Rep `union()`으로 합쳐진 볼트는 2쉘(`χ=4`)이 아닌 단일 솔리드(`χ=2`)이며, 납작한 사각 프레임도 와셔처럼 `χ=0`과 높은 `r_mid_min`을 가져 초기 라벨링에서 프레임이 `Thin Flat Ring`으로 표기됨.
  - **해결:** 와셔 판별 조건에 `Solidity >= 0.58`을 추가해 속이 크게 빈 프레임(`Sol ~ 0.30~0.40`)과 분리하고, 단차형 단일 솔리드 볼트 규칙(`0.55 <= Sol <= 0.82`, `r_max_mid >= 1.9`)을 보강함.
  - **결과:** 32부품 `.step` 어셈블리의 10개 자동 소제목 폴더가 모두 공학적으로 정확히 명명됨(Silhouette **`0.8588`**).

## 4. Results & Demo
- **전체 자동화 테스트 (`pytest`):** **`10 passed in 35.03s`** (경고 0건)
- **v3 단일 `.step` 어셈블리 분해 & 소제목 폴더 정리 (32개 B-Rep 솔리드, 라벨 0개):**
  - 무손실 개별 `.step` 추출: **32 / 32개 (100% 보존)** → **10개 자동 소제목 폴더**(`Washer`, `Bolt`, `Bracket`, `U-Bracket`, `Pipe`, `Flange`, `Frame` 등) + `_ANNOTATION.txt` + `DISASSEMBLY_BOM.md` 생성 (Silhouette **`0.8588`**)
- **v2 복잡 산업용 CAD(150개, 15% 손상 메쉬) Ablation:**
  - v1 (`76.9%` ARI / `90.0%` Purity) → **v2 (`84.1%` ARI / `96.0%` Purity)**
- **v1 기본 6종 CAD(240개, 이름 오염 85%):**
  - 지도 분류 정확도: Rule-based `15.0%` → **AI `100.0%`** (Macro-F1 `1.0000`)

| v3 .STEP Disassembled Part Gallery | Complex CAD Clustering Overview |
| :---: | :---: |
| ![STEP Annotated Gallery](./docs/step_annotated_gallery.png) | ![Complex Clustering Overview](./docs/complex_clustering_overview.png) |

<details>
<summary>빠른 실행 & 소제목별 개별 .step 폴더 확인 (Quick Start)</summary>

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 1) 전체 10개 테스트 실행
.\.venv\Scripts\python.exe -m pytest -v

# 2) [v3 기본] 단일 .step 어셈블리 -> 개별 .step 파트 분해 -> 소제목 폴더 자동 정리
.\.venv\Scripts\python.exe main.py

# 3) 내가 가진 실제 .step / .stp 어셈블리 파일로 바로 실행하기
.\.venv\Scripts\python.exe main.py --input "C:\path\to\your_assembly.step"

# 4) 자동 정리된 개별 .step 소제목 폴더 & SpaceClaim 로컬 시뮬레이터 열기
explorer "outputs\disassembled_parts"
start "outputs\spaceclaim_sim_viewer.html"
```
</details>

## 5. Repository Structure
```text
├── main.py                                      # CLI 진입점 (--mode step/complex/basic, --input <file.step>)
├── spaceclaim/
│   └── run_ai_substructuring_bridge.py          # ANSYS SpaceClaim V23/V252 실시간 AI 브릿지 스크립트
├── src/
│   ├── step_disassembler.py                     # [v3] OpenCASCADE 단일 .step 분해 & 소제목별 .step 폴더 정리기
│   ├── cad_importer.py                          # [v2] 복잡 6종 산업 CAD 생성기 & 멀티바디 STL 분리기
│   ├── geometry_features.py                     # v1(10D) & v2(30D: D2 + 법선 + 손상 복구) 피처 엔진
│   ├── unsupervised_annotator.py                # 2단계(모양→크기) 비지도 군집화 & 공학 소제목·주석 생성
│   ├── spaceclaim_simulator.py                  # SpaceClaim 브릿지 백엔드, Ablation & 로컬 HTML 시뮬레이터
│   ├── cad_generator.py                         # [v1] 기본 6종 파라메트릭 3D CAD(.stl) 생성기
│   ├── train_classifier.py                      # Rule-based vs AI 지도 학습·평가
│   └── substructure_exporter.py                 # 지도 분류 기반 SpaceClaim 스크립트 생성기
├── tests/
│   ├── test_challenges.py                       # 기하 피처·지도 학습·SpaceClaim 테스트
│   ├── test_annotator.py                        # 기본 비지도 군집화 통합 테스트
│   ├── test_v2_simulator.py                     # v2 손상 메쉬·멀티바디 분리·시뮬레이터·Ablation 테스트
│   └── test_v3_step_disassembler.py             # v3 단일 .step 분해 & 소제목 폴더 1:1 보존 검증 테스트
├── docs/
│   ├── step_disassembly_result.png              # [v3] 단일 .step 어셈블리 Before vs After 3D 비교
│   ├── step_annotated_gallery.png               # [v3] 분해된 .step 파트 3D 자동 주석 갤러리
│   ├── step_clustering_overview.png             # [v3] .step 어셈블리 군집화 시각화
│   ├── v1_vs_v2_ablation.png                    # [v2] 복잡 CAD v1 vs v2 Ablation 그래프
│   ├── complex_clustering_overview.png          # [v2] 복잡 CAD 군집화 시각화
│   ├── complex_annotated_gallery.png            # [v2] 복잡 CAD 3D 주석 갤러리
│   └── ...                                      # v1 기본 그래프 4종
├── requirements.txt
└── README.md
```
