
import time
from pathlib import Path

import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE

# 1. Experiment settings
N_TRIALS = 25
N_FOLDS = 10
TOTAL_RUNS = N_TRIALS * N_FOLDS * 5

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

RESULTS_FILE = RESULTS_DIR / "cv_results_25trials.csv"

METRICS = ["Precision", "Recall", "F1", "ROC-AUC"]

# 2. Load data
data = pd.read_csv("data/model_data.csv")

X = data.drop(columns=["at_risk", "id_student"])
y = data["at_risk"]
groups = data["id_student"]

numeric_columns = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_columns = X.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

# 3. Preprocessing
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    ))
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_columns),
    ("cat", categorical_transformer, categorical_columns)
])

# 4. Define models
def get_models(seed):
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            random_state=seed
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=seed,
            n_jobs=-1
        ),
        "SVM": SVC(random_state=seed),
        "Naive Bayes": GaussianNB(),
        "XGBoost": XGBClassifier(
            n_estimators=100,
            eval_metric="logloss",
            random_state=seed,
            n_jobs=4
        )
    }

# 5. Resume previous results if available
if RESULTS_FILE.exists():
    results = pd.read_csv(
        RESULTS_FILE
    ).to_dict("records")

    print(f"Loaded {len(results)} existing results.")
else:
    results = []

completed = {
    (int(row["Trial"]), int(row["Fold"]), row["Model"])
    for row in results
}

start_time = time.time()

# 6. Repeated grouped cross-validation
for trial in range(N_TRIALS):

    seed = 42 + trial

    cv = StratifiedGroupKFold(
        n_splits=N_FOLDS,
        shuffle=True,
        random_state=seed
    )

    print(
        f"\n=== TRIAL {trial + 1}/{N_TRIALS} ===",
        flush=True
    )

    for fold, (train_idx, test_idx) in enumerate(
        cv.split(X, y, groups),
        start=1
    ):
        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]
        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        # Prevent student overlap
        train_students = set(groups.iloc[train_idx])
        test_students = set(groups.iloc[test_idx])

        assert train_students.isdisjoint(test_students)

        for name, classifier in get_models(seed).items():

            key = (trial + 1, fold, name)

            if key in completed:
                continue

            print(
                f"[{len(completed) + 1}/{TOTAL_RUNS}] "
                f"Trial {trial + 1}, Fold {fold}, "
                f"Model: {name}",
                flush=True
            )

            pipeline = Pipeline([
                ("preprocessor", clone(preprocessor)),
                ("smote", SMOTE(random_state=seed)),
                ("classifier", classifier)
            ])

            pipeline.fit(X_train, y_train)

            predictions = pipeline.predict(X_test)

            if name == "SVM":
                scores = pipeline.decision_function(X_test)
            else:
                scores = pipeline.predict_proba(X_test)[:, 1]

            results.append({
                "Trial": trial + 1,
                "Fold": fold,
                "Model": name,
                "Precision": precision_score(
                    y_test, predictions, zero_division=0
                ),
                "Recall": recall_score(
                    y_test, predictions, zero_division=0
                ),
                "F1": f1_score(
                    y_test, predictions, zero_division=0
                ),
                "ROC-AUC": roc_auc_score(
                    y_test, scores
                )
            })

            # Save progress after every model
            temp_file = RESULTS_FILE.with_suffix(".tmp")

            pd.DataFrame(results).to_csv(
                temp_file,
                index=False
            )

            temp_file.replace(RESULTS_FILE)

            completed.add(key)

# 7. Verify experiment completion
results_df = pd.DataFrame(results)

assert len(results_df) == TOTAL_RUNS

assert not results_df.duplicated(
    subset=["Trial", "Fold", "Model"]
).any()

# 8. Calculate mean metrics for each trial
trial_summary = results_df.groupby(
    ["Trial", "Model"]
)[METRICS].mean().reset_index()

trial_summary.to_csv(
    RESULTS_DIR / "trial_summary.csv",
    index=False
)

# 9. Calculate final mean and standard deviation
final_summary = trial_summary.groupby(
    "Model"
)[METRICS].agg(["mean", "std"])

final_summary.columns = [
    f"{metric}_{stat}"
    for metric, stat in final_summary.columns
]

final_summary.to_csv(
    RESULTS_DIR / "final_summary.csv"
)

# 10. Print final results
print("\n=== FINAL EXPERIMENT SUMMARY ===")

print(final_summary.round(4).to_string())

print(f"\nCompleted model evaluations: {len(results_df)}")

print(
    "\nRuntime for this session (minutes):",
    round((time.time() - start_time) / 60, 2)
)

print("\nAll results saved in the results/ folder.")

