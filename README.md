# AI-Driven 3D CAD Substructuring (AI 기반 3D CAD 부품 자동 분류 및 전처리)
> 부산대학교 기계공학부 학생자율연구(SDL, ANSYS SpaceClaim 자동화)에서 출발한, 이름 없이 손상된 3D CAD 어셈블리를 기하학 AI로 자동 분류·정리하는 Python 프로젝트

![3D CAD Part Categories](./docs/cad_samples.png)

## 1. Overview (프로젝트 개요)
- **기간:** 2026.12 *(원본 연구: 2026.05 SDL 학생자율연구)*
- **역할:** 3D 기하학 피처 설계, 파라메트릭 CAD 메쉬 생성기 구축, AI 분류 모델 학습 및 SpaceClaim 스크립트 자동 생성기 구현
- **핵심 기술:** `Python 3.11` `Trimesh` `Shapely` `Scikit-learn` `NumPy` `SciPy` `Matplotlib` `Pytest` `ANSYS SpaceClaim API`
- **해결하려는 문제:** 기존 ANSYS SpaceClaim 자동화 스크립트(`A_Substructuring`)는 `bname.Split()[0].startswith('Bracket')`처럼 부품 **이름 문자열 규칙**에 의존하여, 실제 현업 CAD 파일(`Solid_0001`, `Imported_0024` 등)처럼 이름이 누락·오염되면 자동 분류가 불가능한 한계가 있었습니다. 이를 해결하기 위해 **3D 형상 자체(OBB 종횡비·체적/볼록껍질 비율·관성모멘트·오일러 지표)로 부품을 분류하고 SpaceClaim 실행 코드까지 자동 생성하는 AI 파이프라인**을 구축했습니다.

## 2. System Architecture & Pipeline
- **데이터 생성 (`src/cad_generator.py`):** `Trimesh` + `Shapely`로 6종 기계 부품(`Bolt`, `Nut`, `Pipe`, `Bracket`, `Frame`, `Tank`)의 Watertight STL 메쉬 240개를 생성하고, 무작위 3D 회전 및 85%의 오염된 파일명(`Solid_XXXX.stl`, `Body_XXXX.stl` 등)을 부여합니다.
- **기하학 피처 추출 (`src/geometry_features.py`):** 회전에 불변한 10차원 기계공학/위상 피처 벡터를 추출합니다.
- **AI 분류 및 스크립트 생성 (`src/train_classifier.py`, `src/substructure_exporter.py`):** 규칙 기반 Baseline과 `RandomForest` 모델을 비교 평가하고, ANSYS SpaceClaim V23에서 바로 실행 가능한 서브스트럭처링 `.py` 스크립트를 자동 생성합니다.

![Baseline vs AI Accuracy](./docs/baseline_vs_ai.png)

| 모듈 | 역할 및 핵심 로직 | 검증 결과 |
| :--- | :--- | :--- |
| `src/cad_generator.py` | 6종 파라메트릭 3D STL 생성 (무작위 회전·이름 오염) | Watertight 메쉬 240개 생성 |
| `src/geometry_features.py` | OBB 종횡비, `Solidity`, `Sphericity`, 주 관성모멘트, `Euler Number` 추출 | `pytest` 3개 기하 검증 통과 |
| `src/train_classifier.py` | `StandardScaler` + `RandomForestClassifier(150)` 학습·평가 | 테스트 정확도 **100.0%** |
| `src/substructure_exporter.py` | AI 예측 결과 기반 ANSYS SpaceClaim V23 `.py` 스크립트 생성 | 240개 바디 그룹화 스크립트 출력 |
| `tests/test_challenges.py` | 전체 파이프라인 자동 검증 테스트 | **5 passed** |

## 3. Troubleshooting (문제 해결 과정) ⭐
- **문제 1: 3D 공간에서 부품이 회전할 때 기존 바운딩 박스 기준이 깨지는 문제**
  - **원인:** 축 정렬 바운딩 박스(AABB)는 모델 회전 각도에 따라 X/Y/Z 길이가 달라져 동일한 부품도 다른 피처로 인식됨.
  - **해결:** OBB(Oriented Bounding Box)의 세 변 길이를 크기 순으로 정렬한 종횡비(`d_max/d_mid`, `d_mid/d_min`, `d_max/d_min`)와 주 관성모멘트(`principal_inertia_components`) 비율을 도입해 **완전한 회전 불변 피처**를 구성함.
  - **결과:** 무작위 3D 회전이 적용된 60개 테스트 데이터에서 방향 왜곡 없이 **100.0%** 분류 달성.
- **문제 2: 크기가 비슷한 `Bolt`, `Nut`, `Bracket`의 형상 혼동**
  - **원인:** 단순 부피나 외곽 치수만으로는 L자형 개방 형상(`Bracket`)과 관통 홀이 있는 형상(`Nut`), 2개 파트가 결합된 형상(`Bolt`)을 구분하기 어려움.
  - **해결:** 볼록 껍질 대비 체적 비율(`Solidity`), 구형도(`Sphericity`), 그리고 3D 메쉬 위상 불변량인 오일러 지표(`Euler Number = 2 - 2g`)를 결합함. (`Nut/Pipe/Frame`은 관통 홀로 인해 `Euler=0`, `Bracket/Tank`는 `2`, `Bolt`는 `4`)
  - **결과:** Feature Importance 분석 결과 `Sphericity(0.2204)`와 `Euler Number(0.1725)`가 최상위 핵심 판별 지표로 동작함.
- **문제 3: 기존 SpaceClaim 스크립트의 빈 선택(Empty Selection) 오류 방지**
  - **원인:** 원본 연구 스크립트는 매칭 바디가 하나도 없을 때도 `MoveBodiesToComponent`와 `Delete.Execute`를 호출해 런타임 에러 위험이 있었음.
  - **해결:** `substructure_exporter.py`에서 생성된 스크립트에 빈 그룹 가드(`if not group_sel: continue`, `if dgroup:`)를 추가하고 이름 접두사 추측 대신 AI 판별 바디명 매핑(`GROUP_BODIES`)으로 개선함.

## 4. Results & Demo
- **정량적 성과 (테스트셋 60개 기준, 이름 오염률 85% 조건):**
  - **Rule-based Baseline (SDL 기존 방식) 정확도:** `15.0%` (`0.1500`)
  - **AI Geometry Model (`RandomForest`) 정확도:** **`100.0%`** (`1.0000`) / **Macro-F1: `1.0000`**
  - **단위·통합 테스트 (`pytest`):** `5 passed in 17.77s`
- **시각화 결과:**

| Confusion Matrix | Feature Importance |
| :---: | :---: |
| ![Confusion Matrix](./docs/confusion_matrix.png) | ![Feature Importance](./docs/feature_importance.png) |

<details>
<summary>빠른 실행 방법 (Quick Start)</summary>

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python -m src.cad_generator
pytest tests/test_challenges.py -v
python -m src.train_classifier
python -m src.substructure_exporter
```
</details>

## 5. Repository Structure
```text
├── src/
│   ├── cad_generator.py          # 6종 파라메트릭 3D CAD(.stl) 데이터셋 생성기
│   ├── geometry_features.py      # 10차원 회전 불변 기하학·위상 피처 추출
│   ├── train_classifier.py       # Rule-based vs AI 학습·평가 및 시각화
│   └── substructure_exporter.py  # ANSYS SpaceClaim V23 실행 스크립트 자동 생성기
├── tests/
│   └── test_challenges.py        # 단계별 검증 테스트 (pytest)
├── docs/
│   ├── cad_samples.png           # 6종 부품 3D 형상 및 위상 지표 갤러리
│   ├── baseline_vs_ai.png        # Rule-based vs AI 정확도 비교 그래프
│   ├── confusion_matrix.png      # 혼동 행렬
│   └── feature_importance.png    # 기하학 피처 중요도 그래프
├── requirements.txt
└── README.md
```
