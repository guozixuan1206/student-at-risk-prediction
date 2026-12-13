
import pandas as pd

# 1. Load feature tables
assessment = pd.read_csv(
    "data/assessment_features.csv"
)

vle = pd.read_csv(
    "data/vle_features.csv"
)

# 2. Define student-course identifiers
keys = [
    "code_module",
    "code_presentation",
    "id_student"
]

# 3. Check duplicate identifiers
print("Assessment duplicate keys:",
      assessment.duplicated(keys).sum())

print("VLE duplicate keys:",
      vle.duplicated(keys).sum())

# 4. Merge using a left join
features = assessment.merge(
    vle,
    on=keys,
    how="left",
    validate="one_to_one",
    indicator=True
)

print("\nMerge results:")
print(features["_merge"].value_counts())

features = features.drop(columns=["_merge"])

# 5. Fill missing VLE activity with zero
vle_columns = [
    "total_clicks",
    "forum_clicks",
    "active_days",
    "resource_types_used"
]

features[vle_columns] = (
    features[vle_columns].fillna(0).astype(int)
)

# 6. Handle missing demographic categories
features["imd_band"] = (
    features["imd_band"].fillna("Unknown")
)

# 7. Check target distribution
print("\nAt-risk distribution:")
print(features["at_risk"].value_counts())

# 8. Check remaining missing values
print("\nRemaining missing values:")
print(features.isnull().sum())

# 9. Check final table dimensions
print("\nFinal feature table shape:")
print(features.shape)

# 10. Preview selected features
selected_columns = [
    "id_student",
    "code_module",
    "code_presentation",
    "avg_score",
    "num_assessments",
    "total_clicks",
    "forum_clicks",
    "active_days",
    "resource_types_used",
    "at_risk"
]

print("\nFirst 5 rows:")
print(features[selected_columns].head())

# 11. Save complete feature table
features.to_csv(
    "data/final_features.csv",
    index=False
)

print("\nSaved: data/final_features.csv")
