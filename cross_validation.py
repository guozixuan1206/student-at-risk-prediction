
import time
import pandas as pd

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

# Start with 1 trial. Later change to 25.
N_TRIALS = 1
N_FOLDS = 10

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

results = []
start_time = time.time()

for trial in range(N_TRIALS):
    seed = 42 + trial

    cv = StratifiedGroupKFold(
        n_splits=N_FOLDS,
        shuffle=True,
        random_state=seed
    )

    print(f"\n=== TRIAL {trial + 1} ===", flush=True)

    for fold, (train_idx, test_idx) in enumerate(
        cv.split(X, y, groups),
        start=1
    ):
        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]
        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        # Ensure no student overlaps between train and test
        train_students = set(groups.iloc[train_idx])
        test_students = set(groups.iloc[test_idx])
        assert train_students.isdisjoint(test_students)

        for name, classifier in get_models(seed).items():
            print(
                f"Trial {trial + 1}, Fold {fold}, "
                f"Model: {name}",
                flush=True
            )

            pipeline = Pipeline([
                ("preprocessor", preprocessor),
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

        # Save progress after each fold
        pd.DataFrame(results).to_csv(
            "data/cv_results.csv",
            index=False
        )

results_df = pd.DataFrame(results)

summary = results_df.groupby("Model")[
    ["Precision", "Recall", "F1", "ROC-AUC"]
].agg(["mean", "std"])

print("\n=== CROSS-VALIDATION SUMMARY ===")
print(summary.round(4))

print("\nTotal runtime (minutes):")
print(round((time.time() - start_time) / 60, 2))

print("\nSaved: data/cv_results.csv")
