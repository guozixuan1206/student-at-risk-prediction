 
import pandas as pd
import numpy as np

# 1. Load datasets
students = pd.read_csv("data/studentInfo.csv")
courses = pd.read_csv("data/courses.csv")
assessments = pd.read_csv("data/assessments.csv")
student_assessments = pd.read_csv(
    "data/studentAssessment.csv"
)

# 2. Calculate midterm cut-off for each course
courses["cutoff_day"] = (
    courses["module_presentation_length"] / 2
)

# 3. Merge assessment information
assessment_data = student_assessments.merge(
    assessments,
    on="id_assessment",
    how="inner",
    validate="many_to_one"
)

# 4. Add course-specific cut-off
assessment_data = assessment_data.merge(
    courses[
        ["code_module", "code_presentation", "cutoff_day"]
    ],
    on=["code_module", "code_presentation"],
    how="left",
    validate="many_to_one"
)

# 5. Keep assessments available by midterm
early_assessments = assessment_data[
    (assessment_data["date"].notna()) &
    (assessment_data["date"] <= assessment_data["cutoff_day"]) &
    (assessment_data["date_submitted"] <= assessment_data["cutoff_day"]) &
    (assessment_data["score"].notna()) &
    (assessment_data["is_banked"] == 0)
].copy()

# 6. Aggregate student assessment features
group_cols = [
    "code_module",
    "code_presentation",
    "id_student"
]

assessment_features = early_assessments.groupby(
    group_cols
).agg(
    avg_score=("score", "mean"),
    num_assessments=("score", "count"),
    score_std=("score", "std")
).reset_index()

# 7. Merge features with student records
features = students.merge(
    assessment_features,
    on=group_cols,
    how="left",
    validate="one_to_one"
)

# 8. Create binary classification target
features["at_risk"] = features["final_result"].isin(
    ["Fail", "Withdrawn"]
).astype(int)

# 9. Handle missing assessment features
features["num_assessments"] = (
    features["num_assessments"].fillna(0).astype(int)
)

features["has_early_assessment"] = (
    features["num_assessments"] > 0
).astype(int)

features["score_std"] = features["score_std"].fillna(0)

# 10. Save the feature table
features.to_csv(
    "data/assessment_features.csv",
    index=False
)

# 11. Inspect results
print("Feature table shape:", features.shape)

print("\nFirst 5 rows:")
print(features[
    [
        "id_student",
        "code_module",
        "avg_score",
        "num_assessments",
        "at_risk"
    ]
].head())

print("\nMissing average scores:")
print(features["avg_score"].isna().sum())

print("\nAt-risk distribution:")
print(features["at_risk"].value_counts())

print("\nSaved: data/assessment_features.csv")
