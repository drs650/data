# 타자의 경기 기록을 이용한 OPS 예측 모델

## 1. 분석 주제

타자의 경기 기록을 이용하여 OPS를 예측하는 머신러닝 회귀 모델 개발

## 2. 문제 정의 & 분석 목적

OPS는 타자의 공격력을 종합적으로 평가하는 대표적인 지표이지만, 경기 전에는 알 수 없다.
선수의 기본 타격 기록을 이용해 OPS를 예측하는 머신러닝 모델을 개발하고, 어떤 기록이 OPS에 가장 큰 영향을 미치는지 분석한다.

## 3. 가설

- **H0(귀무가설)**: 타자의 기본 기록은 OPS 예측에 유의한 영향을 미치지 않는다.
- **H1(대립가설)**: 타자의 기본 기록은 OPS 예측에 유의한 영향을 미친다.

## 4. 변수 정의

- **독립변수(X)**: 타석(PA), 타수(AB), 안타(H), 2루타(2B), 3루타(3B), 홈런(HR), 볼넷(BB), 삼진(SO), 도루(SB), 타점(RBI), 득점(R)
- **종속변수(Y)**: OPS
- ※ 출루율(OBP)·장타율(SLG)은 OPS 계산에 직접 쓰이므로 독립변수에서 제외

## 5. 프로젝트 구조

전처리 → 모델 학습 → 평가 과정을 하나의 파이프라인으로 구조화하고, 각 단계를 함수/모듈 단위로 분리해
유지보수와 재실행이 쉽도록 구성했습니다. pandas·scikit-learn을 기반으로 구현했습니다.

```
ops_project/
├── 타자.csv
├── README.md
├── ops_prediction_pipeline.ipynb   # 모듈을 불러와 실행하는 노트북
└── ops_pipeline/                    # 분석 로직 모듈
    ├── config.py         # 공통 설정값 (경로, 변수 목록, 하이퍼파라미터)
    ├── preprocessing.py  # 1단계: 데이터 로드 & 전처리
    ├── models.py         # 2단계: 데이터 분할 & 모델 학습 (선형회귀 / RandomForest)
    ├── evaluate.py         # 3단계: 성능 평가 (MAE, RMSE, R², 5-Fold 교차검증)
    ├── visualize.py        # 시각화 함수 (분포, 상관관계, 예측 비교, 변수 중요도)
    └── pipeline.py         # 전처리→학습→평가를 하나로 묶은 파이프라인 (run_pipeline)
```

**함수 재사용 예시**

```python
# 전체 파이프라인을 한 번에 실행
from ops_pipeline.pipeline import run_pipeline
result = run_pipeline()
result["results_df"]

# 또는 필요한 단계만 따로 실행
from ops_pipeline import preprocessing, models, evaluate
df = preprocessing.preprocess()
X_train, X_test, y_train, y_test, X, y = models.split_data(df)
lr = models.train_linear_regression(X_train, y_train)
```

## 6. 데이터 분할 & 학습 방법

- Train : Test = 80% : 20% (`train_test_split(test_size=0.2, random_state=42)`)
- 5-Fold 교차검증(Cross Validation)으로 일반화 성능 확인 및 성능 편차 감소
- 지도학습(회귀) — OPS는 연속형 수치 데이터

## 7. 모델

| 모델 | 선정 이유 |
|---|---|
| Linear Regression | 변수 간 선형 관계 확인 가능, 결과 해석이 쉬움, Baseline 모델 |
| Random Forest Regressor | 비선형 관계 학습 가능, 변수 간 복잡한 관계 반영, 앙상블로 과적합 완화 |

## 8. 성능 평가 결과

| 모델 | MAE | RMSE | R² |
|---|---|---|---|
| Linear Regression | 0.0375 | 0.0541 | **0.7425** |
| Random Forest Regressor | 0.0528 | 0.0628 | 0.6533 |

**결과 해석**
- 선형회귀가 Random Forest보다 더 높은 R²를 기록했다. OPS-타격기록 관계가 상당히 선형적이라, 복잡한 모델이 오히려 과적합했을 가능성이 있다.
- 회귀계수·변수중요도 모두 홈런·2루타·타점 등 장타력 지표가 OPS 예측에 핵심적이라는 결론이 일치한다.
- 가설 검정 결론: 타자의 기본 기록은 OPS 예측에 유의한 영향을 미친다 → **귀무가설(H0) 기각, 대립가설(H1) 채택**.

## 9. 실행 방법

```bash
pip install pandas numpy scipy scikit-learn matplotlib seaborn

jupyter notebook ops_prediction_pipeline.ipynb
```

`타자.csv`와 `ops_pipeline/` 폴더가 노트북과 같은 위치에 있어야 합니다.

## 10. 팀원별 담당 역할

| 이름 | 담당 파트 |
|---|---|
| (이름 입력) | 데이터 전처리 (`preprocessing.py`) |
| (이름 입력) | 모델 개발 (`models.py`) — 선형회귀 / Random Forest |
| (이름 입력) | 성능 평가 (`evaluate.py`) — MAE·RMSE·R²·교차검증 |
| (이름 입력) | 시각화 (`visualize.py`) — 분포·상관관계·예측결과·변수중요도 |
| (이름 입력) | 파이프라인 통합 및 README 작성 (`pipeline.py`) |

> 팀원 수·역할 분담에 맞게 표를 수정해서 사용하세요.
