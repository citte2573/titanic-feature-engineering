# %% [markdown]
# # [과제3] 특성 공학(Feature Engineering) 파이프라인 구현 및 성능 비교 실험
# - 데이터셋: Kaggle Titanic (train.csv, 891행) — 생존 여부(Survived) 이진 분류
# - 구성: STEP01 데이터 준비 → STEP02 EDA → STEP03 특성 공학 → STEP04 변수 선택 → STEP05 모델 학습/평가 → 실험 비교 → GridSearchCV
# - 재현성: 모든 난수는 `RANDOM_STATE = 42`로 고정, 결과 표는 `results/`, 그림은 `figures/`에 저장

# %%
import os, re, json, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import seaborn as sns

from sklearn.model_selection import (train_test_split, StratifiedKFold,
                                     RepeatedStratifiedKFold, cross_validate, GridSearchCV)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (OneHotEncoder, OrdinalEncoder, StandardScaler,
                                   MinMaxScaler, RobustScaler, FunctionTransformer)
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)

# 한글 폰트 설정 (없으면 기본 폰트 사용)
for cand in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
             "C:/Windows/Fonts/malgun.ttf", "/System/Library/Fonts/AppleSDGothicNeo.ttc"]:
    if os.path.exists(cand):
        font_manager.fontManager.addfont(cand)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=cand).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False
sns.set_theme(style="whitegrid", font=plt.rcParams["font.family"])

def savefig(name):
    plt.tight_layout()
    plt.savefig(f"figures/{name}.png", dpi=150, bbox_inches="tight")
    plt.close()

# %% [markdown]
# ## STEP 01. 데이터 준비

# %%
# 원본: https://www.kaggle.com/competitions/titanic/data 의 train.csv
df = pd.read_csv("train.csv")
TARGET = "Survived"
print("shape:", df.shape)
print(df.dtypes)
df.head()

# %%
col_desc = pd.DataFrame({
    "컬럼": ["PassengerId", "Survived", "Pclass", "Name", "Sex", "Age", "SibSp",
             "Parch", "Ticket", "Fare", "Cabin", "Embarked"],
    "설명": ["승객 ID(식별자)", "생존 여부 (0=사망, 1=생존) — 타겟", "객실 등급 (1/2/3등석)",
             "이름(호칭 포함)", "성별", "나이", "함께 탑승한 형제·배우자 수",
             "함께 탑승한 부모·자녀 수", "티켓 번호", "운임", "객실 번호", "탑승 항구 (C/Q/S)"],
    "유형": ["ID", "범주(이진)", "범주(순서)", "텍스트", "범주", "수치", "수치",
             "수치", "텍스트", "수치", "텍스트", "범주"],
})
col_desc["결측 수"] = [int(df[c].isna().sum()) for c in col_desc["컬럼"]]
col_desc.to_csv("results/column_description.csv", index=False)
col_desc

# %% [markdown]
# ## STEP 02. 탐색적 데이터 분석 (EDA)

# %%
# (1) 결측치 비율
missing = (df.isna().mean() * 100).sort_values(ascending=False)
missing = missing[missing > 0].round(2)
print(missing)
missing.to_csv("results/missing_ratio.csv", header=["missing_%"])
plt.figure(figsize=(6, 3))
sns.barplot(x=missing.values, y=missing.index, color="#4C72B0")
for i, v in enumerate(missing.values):
    plt.text(v + 1, i, f"{v:.1f}%", va="center")
plt.xlabel("결측 비율 (%)"); plt.title("컬럼별 결측치 비율"); plt.xlim(0, 100)
savefig("01_missing_ratio")

# %%
# (2) 타겟 분포 (불균형 확인)
tgt = df[TARGET].value_counts().sort_index()
print(tgt, (tgt / len(df)).round(3))
plt.figure(figsize=(4, 3.2))
ax = sns.countplot(x=TARGET, data=df, palette=["#C44E52", "#55A868"])
for p in ax.patches:
    ax.annotate(f"{int(p.get_height())} ({p.get_height()/len(df):.1%})",
                (p.get_x() + p.get_width() / 2, p.get_height()), ha="center", va="bottom")
ax.set_xticklabels(["사망(0)", "생존(1)"]); plt.title("타겟(Survived) 분포")
savefig("02_target_countplot")

# %%
# (3) 수치형 변수 분포 — Histogram
num_cols = ["Age", "Fare", "SibSp", "Parch"]
fig, axes = plt.subplots(1, 4, figsize=(14, 3.2))
for ax, c in zip(axes, num_cols):
    sns.histplot(data=df, x=c, hue=TARGET, bins=30, ax=ax, kde=(c in ["Age", "Fare"]),
                 palette=["#C44E52", "#55A868"], element="step")
    ax.set_title(f"{c} 분포 (skew={df[c].skew():.2f})")
savefig("03_histograms")

# %%
# (4) 이상치 탐색 — Boxplot + IQR
fig, axes = plt.subplots(1, 4, figsize=(14, 3.2))
for ax, c in zip(axes, num_cols):
    sns.boxplot(data=df, x=TARGET, y=c, ax=ax, palette=["#C44E52", "#55A868"])
    ax.set_title(f"{c} by Survived")
savefig("04_boxplots")

def iqr_outliers(s):
    q1, q3 = s.quantile([.25, .75]); iqr = q3 - q1
    return int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
outlier_tbl = pd.DataFrame({
    "변수": num_cols,
    "IQR 이상치 수": [iqr_outliers(df[c].dropna()) for c in num_cols],
    "최솟값": [df[c].min() for c in num_cols],
    "최댓값": [df[c].max() for c in num_cols],
    "왜도": [round(df[c].skew(), 2) for c in num_cols],
})
outlier_tbl["이상치 비율(%)"] = (outlier_tbl["IQR 이상치 수"] / df[num_cols].notna().sum().values * 100).round(1)
outlier_tbl.to_csv("results/outliers.csv", index=False)
outlier_tbl

# %%
# (5) 범주형 변수 vs 생존 — Barplot (생존율)
fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
for ax, c in zip(axes, ["Sex", "Pclass", "Embarked"]):
    sns.barplot(data=df, x=c, y=TARGET, ax=ax, color="#4C72B0", errorbar=("ci", 95))
    ax.set_ylabel("생존율"); ax.set_title(f"{c}별 생존율"); ax.set_ylim(0, 1)
savefig("05_categorical_survival")
cat_rates = {c: df.groupby(c)[TARGET].agg(["mean", "count"]).round(3) for c in ["Sex", "Pclass", "Embarked"]}
for c, t in cat_rates.items():
    print(c, "\n", t, "\n")

# %%
# (6) 상관관계 — Heatmap (성별은 0/1로 변환하여 포함)
corr_df = df[["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare"]].copy()
corr_df["Sex_male"] = (df["Sex"] == "male").astype(int)
corr = corr_df.corr()
plt.figure(figsize=(6.5, 5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1, square=True)
plt.title("상관계수 Heatmap (Pearson)")
savefig("06_corr_heatmap")
corr["Survived"].sort_values().to_csv("results/corr_with_target.csv")
corr["Survived"].sort_values()

# %% [markdown]
# ## STEP 03. 특성 공학 파이프라인
# 파생 변수는 **행 단위로만 계산되는(stateless) 변환**이므로 `FunctionTransformer`로 Pipeline 안에 넣어
# 학습/검증 데이터 간 정보 누수 없이 적용한다. 결측치 대치·인코딩·스케일링은 `ColumnTransformer`에서 학습 데이터로만 fit 된다.

# %%
TITLE_MAP = {"Mr": "Mr", "Miss": "Miss", "Mlle": "Miss", "Ms": "Miss", "Mrs": "Mrs", "Mme": "Mrs",
             "Master": "Master"}

def add_features(X):
    X = X.copy()
    # 1) Title: 이름의 호칭 (성별·나이·사회적 지위를 함께 담는 변수)
    title = X["Name"].str.extract(r",\s*([^\.]+)\.", expand=False).str.strip()
    X["Title"] = title.map(TITLE_MAP).fillna("Rare")
    # 2) FamilySize = SibSp + Parch + 1, IsAlone
    X["FamilySize"] = X["SibSp"] + X["Parch"] + 1
    X["IsAlone"] = (X["FamilySize"] == 1).astype(int)
    # 3) FarePerPerson: 운임을 가족 인원으로 나눈 1인당 운임 (가족 단위 티켓 보정)
    X["FarePerPerson"] = X["Fare"] / X["FamilySize"]
    # 4) AgeGroup: 나이 구간 (결측은 'Unknown' 범주로 보존)
    X["AgeGroup"] = pd.cut(X["Age"], bins=[0, 12, 18, 35, 60, 120],
                           labels=["Child", "Teen", "YoungAdult", "Adult", "Senior"]).astype(object)
    X["AgeGroup"] = X["AgeGroup"].fillna("Unknown")
    # 5) HasCabin: 객실 번호 기록 여부 (77% 결측 → 원 변수 대신 정보만 추출)
    X["HasCabin"] = X["Cabin"].notna().astype(int)
    return X

NUM_FEATS = ["Age", "Fare", "SibSp", "Parch", "FamilySize", "FarePerPerson"]
CAT_FEATS = ["Pclass", "Sex", "Embarked", "Title", "AgeGroup"]
BIN_FEATS = ["IsAlone", "HasCabin"]
DERIVED = ["Title", "FamilySize", "IsAlone", "FarePerPerson", "AgeGroup", "HasCabin"]

fe_demo = add_features(df)
print(fe_demo[DERIVED].head())
print(fe_demo["Title"].value_counts())
fe_demo[DERIVED + [TARGET]].head(8).to_csv("results/derived_feature_sample.csv", index=False)

# %%
# 파생 변수와 생존율 관계 시각화
fig, axes = plt.subplots(1, 4, figsize=(15, 3.2))
for ax, c in zip(axes, ["Title", "FamilySize", "AgeGroup", "HasCabin"]):
    order = None
    if c == "AgeGroup":
        order = ["Child", "Teen", "YoungAdult", "Adult", "Senior", "Unknown"]
    sns.barplot(data=fe_demo, x=c, y=TARGET, ax=ax, color="#8172B3", order=order, errorbar=None)
    ax.set_ylabel("생존율"); ax.set_title(f"파생변수 {c}별 생존율"); ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=30)
savefig("07_derived_features")

# %%
SCALERS = {"none": "passthrough", "standard": StandardScaler(), "minmax": MinMaxScaler(),
           "robust": RobustScaler()}

def make_preprocessor(impute="mean", encoding="onehot", scaling="standard"):
    """impute: mean / median / most_frequent, encoding: onehot / label, scaling: none/standard/minmax/robust"""
    num_pipe = Pipeline([("imputer", SimpleImputer(strategy=impute)),
                         ("scaler", SCALERS[scaling] if scaling == "none" else
                          type(SCALERS[scaling])())])
    if encoding == "onehot":
        enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    else:  # Label Encoding (피처용이므로 OrdinalEncoder 사용 = 열 단위 Label Encoding)
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    cat_steps = [("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", enc)]
    if encoding == "label" and scaling != "none":
        cat_steps.append(("scaler", type(SCALERS[scaling])()))  # 정수 코드도 동일 스케일러 적용
    cat_pipe = Pipeline(cat_steps)
    return ColumnTransformer([("num", num_pipe, NUM_FEATS),
                              ("cat", cat_pipe, CAT_FEATS),
                              ("bin", "passthrough", BIN_FEATS)],
                             verbose_feature_names_out=False)

def get_models():
    return {
        "LogisticRegression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        "RandomForest": RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
        "XGBoost": XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4,
                                 eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=2),
        "LightGBM": LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15,
                                   random_state=RANDOM_STATE, verbose=-1, n_jobs=2),
    }

TOP_N = 10
def make_pipeline(model, impute="mean", encoding="onehot", scaling="standard", fs=False, top_n=TOP_N):
    steps = [("fe", FunctionTransformer(add_features)),
             ("prep", make_preprocessor(impute, encoding, scaling))]
    if fs:  # Random Forest 중요도 상위 N개 선택
        steps.append(("fs", SelectFromModel(
            RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
            max_features=top_n, threshold=-np.inf)))
    steps.append(("model", model))
    return Pipeline(steps)

# Base: 전처리·파생변수 없이 원본 수치형 컬럼만 사용
BASE_FEATS = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
def make_base_pipeline(model, name):
    sel = ColumnTransformer([("raw", "passthrough", BASE_FEATS)])
    steps = [("select", sel)]
    if name == "LogisticRegression":
        # LR은 NaN 입력 불가 → 실행을 위한 최소 처리로 상수 0 채움 (통계 기반 대치 아님)
        steps.append(("fill0", SimpleImputer(strategy="constant", fill_value=0)))
    steps.append(("model", model))  # RF(sklearn≥1.4)/XGB/LGBM은 NaN을 자체 처리
    return Pipeline(steps)

# %% [markdown]
# ### 데이터 분할
# Stratified 80/20 분할(테스트 179명). 테스트셋이 작아 분산이 크므로 학습셋에서 5-Fold CV도 함께 보고한다.

# %%
X = df.drop(columns=[TARGET])
y = df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y,
                                                    random_state=RANDOM_STATE)
print(X_train.shape, X_test.shape, y_train.mean().round(3), y_test.mean().round(3))
CV5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

def evaluate(pipe, Xtr=X_train, ytr=y_train, Xte=X_test, yte=y_test):
    cv = cross_validate(pipe, Xtr, ytr, cv=CV5, scoring=["accuracy", "roc_auc"])
    pipe.fit(Xtr, ytr)
    pred = pipe.predict(Xte); proba = pipe.predict_proba(Xte)[:, 1]
    tr_acc = accuracy_score(ytr, pipe.predict(Xtr))
    return {
        "Accuracy": accuracy_score(yte, pred), "Precision": precision_score(yte, pred),
        "Recall": recall_score(yte, pred), "F1": f1_score(yte, pred),
        "ROC-AUC": roc_auc_score(yte, proba),
        "CV_Acc": cv["test_accuracy"].mean(), "CV_Acc_std": cv["test_accuracy"].std(),
        "CV_AUC": cv["test_roc_auc"].mean(),
        "Train_Acc": tr_acc, "Gap(Train-Test)": tr_acc - accuracy_score(yte, pred),
    }, proba

# %% [markdown]
# ## 5. 실험 비교 (Base / Exp-1 / Exp-2 / Exp-3) × 4개 모델

# %%
EXPERIMENTS = {
    "Base":  None,
    "Exp-1": dict(impute="mean", encoding="onehot", scaling="standard", fs=False),
    "Exp-2": dict(impute="median", encoding="label", scaling="minmax", fs=True),
    "Exp-3": dict(impute="most_frequent", encoding="onehot", scaling="robust", fs=True),
}
rows, probas = [], {}
for exp, cfg in EXPERIMENTS.items():
    for mname, model in get_models().items():
        pipe = make_base_pipeline(model, mname) if cfg is None else make_pipeline(model, **cfg)
        res, proba = evaluate(pipe)
        probas[(exp, mname)] = proba
        rows.append({"실험": exp, "모델": mname, **res})
        print(f"{exp:6s} {mname:18s} Acc={res['Accuracy']:.4f} AUC={res['ROC-AUC']:.4f} CV_Acc={res['CV_Acc']:.4f}")
main_results = pd.DataFrame(rows)
main_results.round(4).to_csv("results/main_experiments.csv", index=False)
main_results.round(4)

# %%
# 실험×모델 성능 Heatmap
fig, axes = plt.subplots(1, 3, figsize=(15, 3.6))
for ax, metric in zip(axes, ["Accuracy", "F1", "ROC-AUC"]):
    pv = main_results.pivot(index="실험", columns="모델", values=metric)
    sns.heatmap(pv, annot=True, fmt=".3f", cmap="YlGnBu", ax=ax, cbar=False)
    ax.set_title(f"Test {metric}"); ax.set_xlabel(""); ax.tick_params(axis="x", rotation=20)
savefig("08_experiment_heatmap")

# CV 정확도 (mean ± std)
plt.figure(figsize=(9, 3.6))
order = list(EXPERIMENTS)
pv = main_results.pivot(index="실험", columns="모델", values="CV_Acc").loc[order]
sd = main_results.pivot(index="실험", columns="모델", values="CV_Acc_std").loc[order]
pv.plot(kind="bar", yerr=sd, ax=plt.gca(), capsize=3, width=0.8)
plt.ylim(0.6, 0.9); plt.ylabel("5-Fold CV Accuracy"); plt.xticks(rotation=0)
plt.title("실험별 5-Fold CV 정확도 (학습셋, ±1 std)"); plt.legend(fontsize=8, ncol=4, loc="upper left")
savefig("09_cv_accuracy")

# %%
# ROC 곡선 — 실험별 최고 모델
plt.figure(figsize=(5.2, 4.6))
for exp in EXPERIMENTS:
    sub = main_results[main_results["실험"] == exp]
    best = sub.loc[sub["ROC-AUC"].idxmax()]
    fpr, tpr, _ = roc_curve(y_test, probas[(exp, best["모델"])])
    plt.plot(fpr, tpr, label=f"{exp} ({best['모델']}) AUC={best['ROC-AUC']:.3f}")
plt.plot([0, 1], [0, 1], "k--", lw=1); plt.xlabel("FPR"); plt.ylabel("TPR")
plt.title("실험별 최고 모델 ROC 곡선"); plt.legend(fontsize=8)
savefig("10_roc_curves")

# %% [markdown]
# ## STEP 03 세부 비교 (Ablation)
# 한 번에 한 요소만 바꾸고 나머지는 고정한다. 테스트셋 179명은 1명 차이가 정확도 0.56%p이므로,
# 세부 비교는 **전체 891행에 대해 5-Fold × 3회 반복 CV**로 평균을 내 노이즈를 줄였다.
# 고정 조건: median 대치 / One-Hot / Standard / 변수선택 없음.

# %%
RCV = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=RANDOM_STATE)
def cv_score(pipe, Xd=X, yd=y):
    r = cross_validate(pipe, Xd, yd, cv=RCV, scoring=["accuracy", "roc_auc", "f1"])
    return r["test_accuracy"].mean(), r["test_roc_auc"].mean(), r["test_f1"].mean()

ablation = []
DEFAULT = dict(impute="median", encoding="onehot", scaling="standard")
def run_ablation(factor, values, Xd=X, yd=y, label_fn=str):
    for v in values:
        cfg = {**DEFAULT, factor: v}
        for mname, model in get_models().items():
            acc, auc, f1 = cv_score(make_pipeline(model, **cfg), Xd, yd)
            ablation.append({"비교항목": factor, "설정": label_fn(v), "모델": mname,
                             "CV_Acc": acc, "CV_AUC": auc, "CV_F1": f1, "n": len(yd)})

# 3-1 결측치 처리: mean / median / most_frequent + Drop NA (Age 결측 행 삭제)
run_ablation("impute", ["mean", "median", "most_frequent"])
mask = X["Age"].notna()
for mname, model in get_models().items():
    acc, auc, f1 = cv_score(make_pipeline(model, **DEFAULT), X[mask], y[mask])
    ablation.append({"비교항목": "impute", "설정": "dropna(Age)", "모델": mname,
                     "CV_Acc": acc, "CV_AUC": auc, "CV_F1": f1, "n": int(mask.sum())})
# 3-2 인코딩
run_ablation("encoding", ["onehot", "label"])
# 3-3 스케일링
run_ablation("scaling", ["none", "standard", "minmax", "robust"])
ablation_df = pd.DataFrame(ablation)
ablation_df.round(4).to_csv("results/ablation.csv", index=False)

for f in ["impute", "encoding", "scaling"]:
    print(ablation_df[ablation_df["비교항목"] == f]
          .pivot(index="설정", columns="모델", values="CV_Acc").round(4), "\n")

# %%
fig, axes = plt.subplots(1, 3, figsize=(16, 3.8))
titles = {"impute": "3-1 결측치 처리", "encoding": "3-2 범주형 인코딩", "scaling": "3-3 스케일링"}
for ax, f in zip(axes, ["impute", "encoding", "scaling"]):
    sub = ablation_df[ablation_df["비교항목"] == f]
    sns.barplot(data=sub, x="모델", y="CV_Acc", hue="설정", ax=ax)
    ax.set_ylim(0.75, 0.86); ax.set_title(f"{titles[f]} (반복 CV 정확도)")
    ax.tick_params(axis="x", rotation=15); ax.set_xlabel(""); ax.legend(fontsize=7, loc="lower right")
savefig("11_ablation")

# %%
# 3-4 파생 변수 기여도: 파생 변수 제거 vs 포함 (동일 전처리)
ORIG_NUM = ["Age", "Fare", "SibSp", "Parch"]; ORIG_CAT = ["Pclass", "Sex", "Embarked"]
def make_orig_pipeline(model):
    prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), ORIG_NUM),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), ORIG_CAT)])
    return Pipeline([("prep", prep), ("model", model)])
derived_rows = []
for mname, model in get_models().items():
    a0 = cv_score(make_orig_pipeline(model)); a1 = cv_score(make_pipeline(model, **DEFAULT))
    derived_rows.append({"모델": mname, "원본변수만_Acc": a0[0], "파생포함_Acc": a1[0],
                         "원본변수만_AUC": a0[1], "파생포함_AUC": a1[1]})
derived_df = pd.DataFrame(derived_rows)
derived_df["Acc_향상(%p)"] = (derived_df["파생포함_Acc"] - derived_df["원본변수만_Acc"]) * 100
derived_df.round(4).to_csv("results/derived_contribution.csv", index=False)
derived_df.round(4)

# %% [markdown]
# ## STEP 04. 변수 선택 (Random Forest Feature Importance)

# %%
prep = make_preprocessor(**DEFAULT)
Xt_train = prep.fit_transform(add_features(X_train), y_train)
feat_names = prep.get_feature_names_out()
rf_imp = RandomForestClassifier(n_estimators=500, random_state=RANDOM_STATE, n_jobs=-1).fit(Xt_train, y_train)
imp = pd.Series(rf_imp.feature_importances_, index=feat_names).sort_values(ascending=False)
imp.round(4).to_csv("results/feature_importance.csv", header=["importance"])
print("총 변수 수(One-Hot 후):", len(imp))
print(imp.head(TOP_N))

plt.figure(figsize=(7, 6))
colors = ["#4C72B0" if i < TOP_N else "#C0C0C0" for i in range(len(imp))]
sns.barplot(x=imp.values, y=imp.index, palette=colors)
plt.axhline(TOP_N - 0.5, color="red", ls="--", lw=1)
plt.text(imp.values.max() * 0.55, TOP_N - 1, f"상위 {TOP_N}개 선택", color="red")
plt.title("Random Forest Feature Importance (One-Hot 후 전체 변수)"); plt.xlabel("Importance (MDI)")
savefig("12_feature_importance")

# %%
# 선택 전/후 성능 비교 (Exp-2, Exp-3 설정에서 FS on/off) + 과적합(Train-Test Gap)
fs_rows = []
for exp in ["Exp-2", "Exp-3"]:
    for fs in [False, True]:
        cfg = {**EXPERIMENTS[exp], "fs": fs}
        for mname, model in get_models().items():
            res, _ = evaluate(make_pipeline(model, **cfg))
            acc_r, auc_r, _ = cv_score(make_pipeline(model, **cfg))
            fs_rows.append({"설정": exp, "FeatureSelection": "O (상위10)" if fs else "X (전체)",
                            "모델": mname, "Test_Acc": res["Accuracy"], "Test_AUC": res["ROC-AUC"],
                            "RepCV_Acc": acc_r, "Train_Acc": res["Train_Acc"], "Gap": res["Gap(Train-Test)"]})
fs_df = pd.DataFrame(fs_rows)
fs_df.round(4).to_csv("results/feature_selection_compare.csv", index=False)
fs_df.round(4)

# %%
# 선택 변수 개수 N에 따른 성능 곡선 (RF, LR)
n_list = [3, 5, 7, 10, 13, 16, len(imp)]
curve = []
for n in n_list:
    for mname in ["LogisticRegression", "RandomForest"]:
        model = get_models()[mname]
        acc, auc, _ = cv_score(make_pipeline(model, **DEFAULT, fs=(n < len(imp)), top_n=n))
        curve.append({"N": n, "모델": mname, "CV_Acc": acc, "CV_AUC": auc})
curve_df = pd.DataFrame(curve)
curve_df.round(4).to_csv("results/topn_curve.csv", index=False)
plt.figure(figsize=(6, 3.6))
sns.lineplot(data=curve_df, x="N", y="CV_Acc", hue="모델", marker="o")
plt.axvline(TOP_N, color="gray", ls=":"); plt.title("선택 변수 개수(N)에 따른 반복 CV 정확도")
plt.xlabel("상위 N개 변수"); savefig("13_topn_curve")
curve_df.pivot(index="N", columns="모델", values="CV_Acc").round(4)

# %% [markdown]
# ## 가산점: Pipeline + GridSearchCV
# 전처리 선택지(대치 방법·스케일러)와 모델 하이퍼파라미터를 하나의 Pipeline 안에서 동시에 탐색한다.

# %%
grid_specs = {
    "LogisticRegression": {"prep__num__imputer__strategy": ["mean", "median"],
                           "prep__num__scaler": [StandardScaler(), RobustScaler()],
                           "model__C": [0.1, 0.3, 1, 3]},
    "RandomForest": {"prep__num__imputer__strategy": ["mean", "median"],
                     "model__n_estimators": [300], "model__max_depth": [4, 6, 8, None],
                     "model__min_samples_leaf": [1, 3, 5]},
    "XGBoost": {"model__max_depth": [3, 4, 5], "model__learning_rate": [0.03, 0.1],
                "model__n_estimators": [200, 400], "model__subsample": [0.8, 1.0]},
    "LightGBM": {"model__num_leaves": [7, 15, 31], "model__learning_rate": [0.03, 0.1],
                 "model__n_estimators": [200, 400], "model__min_child_samples": [10, 20]},
}
gs_rows, best_pipes = [], {}
for mname, model in get_models().items():
    pipe = make_pipeline(model, **DEFAULT)
    gs = GridSearchCV(pipe, grid_specs[mname], cv=CV5, scoring="accuracy", n_jobs=1)
    gs.fit(X_train, y_train)
    best_pipes[mname] = gs.best_estimator_
    pred = gs.predict(X_test); proba = gs.predict_proba(X_test)[:, 1]
    params = {k.replace("model__", "").replace("prep__num__", ""): (type(v).__name__ if hasattr(v, "fit") else v)
              for k, v in gs.best_params_.items()}
    gs_rows.append({"모델": mname, "Best_CV_Acc": gs.best_score_,
                    "Test_Acc": accuracy_score(y_test, pred), "Precision": precision_score(y_test, pred),
                    "Recall": recall_score(y_test, pred), "F1": f1_score(y_test, pred),
                    "ROC-AUC": roc_auc_score(y_test, proba), "Best_Params": json.dumps(params)})
    print(mname, round(gs.best_score_, 4), params)
gs_df = pd.DataFrame(gs_rows)
gs_df.round(4).to_csv("results/gridsearch.csv", index=False)
gs_df.round(4)

# %%
# 결과 요약 저장
summary = {
    "shape": list(df.shape), "train": list(X_train.shape), "test": list(X_test.shape),
    "target_ratio": df[TARGET].value_counts(normalize=True).round(4).to_dict(),
    "top_features": imp.head(TOP_N).round(4).to_dict(),
}
with open("results/summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print("완료: results/, figures/ 에 저장됨")
