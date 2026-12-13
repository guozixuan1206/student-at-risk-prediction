
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

# Load modeling data
data = pd.read_csv("data/model_data.csv")

# Features, target and student groups
X = data.drop(columns=["at_risk", "id_student"])
y = data["at_risk"]
groups = data["id_student"]

# Create 10-fold grouped cross-validation
cv = StratifiedGroupKFold(
    n_splits=10,
    shuffle=True,
    random_state=42
)

print("=== 10-FOLD GROUP CROSS-VALIDATION ===")

for fold, (train_idx, test_idx) in enumerate(
    cv.split(X, y, groups),
    start=1
):
    train_students = set(groups.iloc[train_idx])
    test_students = set(groups.iloc[test_idx])

    overlap = train_students.intersection(test_students)

    train_risk_rate = y.iloc[train_idx].mean()
    test_risk_rate = y.iloc[test_idx].mean()

    print(
        f"Fold {fold}: "
        f"Train={len(train_idx)}, "
        f"Test={len(test_idx)}, "
        f"Student overlap={len(overlap)}, "
        f"Train risk={train_risk_rate:.2%}, "
        f"Test risk={test_risk_rate:.2%}"
    )

    # Verify that no student appears on both sides
    assert len(overlap) == 0

print("\nAll 10 folds passed the student overlap check!")
