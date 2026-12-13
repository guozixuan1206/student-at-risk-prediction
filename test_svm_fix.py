
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.svm import SVC

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE

# 1. Load data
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

# 2. Preprocessing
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

# 3. Cross-validation
cv = StratifiedGroupKFold(
    n_splits=10,
    shuffle=True,
    random_state=42
)

# 4. Test folds 1 and 2
for fold, (train_idx, test_idx) in enumerate(
    cv.split(X, y, groups),
    start=1
):
    if fold > 2:
        break

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]
    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("smote", SMOTE(random_state=42)),
        ("classifier", SVC(random_state=42))
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    # SVM decision scores, not calibrated probabilities
    scores = model.decision_function(X_test)

    print(f"\n=== FOLD {fold} ===")
    print("Precision:", round(
        precision_score(y_test, predictions), 4
    ))
    print("Recall:", round(
        recall_score(y_test, predictions), 4
    ))
    print("F1:", round(
        f1_score(y_test, predictions), 4
    ))
    print("ROC-AUC:", round(
        roc_auc_score(y_test, scores), 4
    ))
