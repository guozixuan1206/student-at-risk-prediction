
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE

# 1. Load modeling data
data = pd.read_csv("data/model_data.csv")

# 2. Separate features and target
# Student ID is an identifier, not a predictive feature.
X = data.drop(columns=["at_risk", "id_student"])
y = data["at_risk"]

# 3. Identify numerical and categorical columns
numeric_columns = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_columns = X.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

print("Numeric features:", numeric_columns)
print("Categorical features:", categorical_columns)

# 4. Numerical preprocessing
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# 5. Categorical preprocessing
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(
        strategy="most_frequent"
    )),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    ))
])

# 6. Combine preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_columns),
        ("cat", categorical_transformer, categorical_columns)
    ]
)

# 7. Build training pipeline
# SMOTE is applied only when fitting training data.
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("smote", SMOTE(random_state=42)),
    ("classifier", LogisticRegression(
        max_iter=2000,
        random_state=42
    ))
])

# 8. Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# 9. Train the model
model.fit(X_train, y_train)

# 10. Make predictions
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# 11. Evaluate performance
print("\n=== LOGISTIC REGRESSION RESULTS ===")
print("Precision:", round(
    precision_score(y_test, y_pred), 4
))
print("Recall:", round(
    recall_score(y_test, y_pred), 4
))
print("F1 Score:", round(
    f1_score(y_test, y_pred), 4
))
print("ROC-AUC:", round(
    roc_auc_score(y_test, y_prob), 4
))
