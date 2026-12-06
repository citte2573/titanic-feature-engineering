# [과제3] Titanic 특성 공학 파이프라인 및 성능 비교 실험

Kaggle Titanic(train.csv, 891행)으로 결측치 처리 · 범주형 인코딩 · 스케일링 · 파생변수 · 변수선택 전략을 비교하고,
Logistic Regression / Random Forest / XGBoost / LightGBM 성능을 평가합니다.

## 구성
| 파일 | 내용 |
|---|---|
| `titanic_fe_pipeline.ipynb` | 전체 분석 노트북 (실행 결과 포함) |
| `titanic_fe_pipeline.py` | 동일 코드의 스크립트 버전 |
| `train.csv` | Kaggle Titanic train 데이터 |
| `results/` | 실험 결과 표 (CSV) |
| `figures/` | EDA·실험 그래프 (PNG) |

## 실행
```bash
pip install -r requirements.txt
python titanic_fe_pipeline.py      # 또는 jupyter로 .ipynb 실행
```
모든 난수는 `random_state=42`로 고정되어 같은 결과가 재현됩니다. (전체 실행 약 10분)

## 실험 설계
| 실험 | 결측치 처리 | 인코딩 | 스케일링 | Feature Selection |
|---|---|---|---|---|
| Base | 없음 | 없음 | 없음 | 없음 |
| Exp-1 | Mean | One-Hot | Standard | X |
| Exp-2 | Median | Label | MinMax | O (RF 중요도 상위 10) |
| Exp-3 | Most Frequent | One-Hot | Robust | O (RF 중요도 상위 10) |

파생변수: Title, FamilySize, IsAlone, FarePerPerson, AgeGroup, HasCabin
가산점: sklearn `Pipeline` + `GridSearchCV`, 분류 지표 5종(Accuracy/Precision/Recall/F1/ROC-AUC)

## 주요 결과
- Base(원본 수치형 5개) 대비 전체 파이프라인: 테스트 정확도 0.60–0.67 → 0.78–0.83
- One-Hot은 Logistic Regression에서 Label 대비 +3.1%p, 트리 모델에서는 Label이 같거나 약간 우세
- 최종 최고: GridSearchCV 튜닝 Logistic Regression — Accuracy 0.838, ROC-AUC 0.880
