
import pandas as pd

# 1. Load datasets
features = pd.read_csv("data/final_features.csv")
registration = pd.read_csv(
    "data/studentRegistration.csv"
)
courses = pd.read_csv("data/courses.csv")

# 2. Define matching keys
keys = [
    "code_module",
    "code_presentation",
    "id_student"
]

course_keys = [
    "code_module",
    "code_presentation"
]

# 3. Calculate midterm cutoff
courses["cutoff_day"] = (
    courses["module_presentation_length"] / 2
)

# 4. Add registration information
registration = registration.merge(
    courses[course_keys + ["cutoff_day"]],
    on=course_keys,
    how="left",
    validate="many_to_one"
)

# 5. Merge registration with features
data = features.merge(
    registration[
        keys + [
            "date_registration",
            "date_unregistration",
            "cutoff_day"
        ]
    ],
    on=keys,
    how="left",
    validate="one_to_one"
)

print("Original records:", len(data))

# 6. Identify students already withdrawn at midterm
withdrawn_early = (
    data["date_unregistration"].notna()
    & (
        data["date_unregistration"]
        <= data["cutoff_day"]
    )
)

# 7. Identify students registered after midterm
registered_late = (
    data["date_registration"].notna()
    & (
        data["date_registration"]
        > data["cutoff_day"]
    )
)

# 8. Keep students eligible for midterm prediction
model_data = data.loc[
    ~withdrawn_early & ~registered_late
].copy()

print("Eligible records:", len(model_data))

# 9. Remove fields that should not be model inputs
# final_result is the original outcome label.
# Registration dates are used only for eligibility.
columns_to_remove = [
    "final_result",
    "date_registration",
    "date_unregistration",
    "cutoff_day"
]

model_data = model_data.drop(
    columns=columns_to_remove
)

# 10. Check final target distribution
print("\nAt-risk distribution:")
print(model_data["at_risk"].value_counts())

print("\nAt-risk percentages:")
print(
    model_data["at_risk"].value_counts(
        normalize=True
    ) * 100
)

# 11. Check missing values
print("\nRemaining missing values:")
print(model_data.isnull().sum())

# 12. Check final dimensions
print("\nModel data shape:")
print(model_data.shape)

# 13. Save modeling dataset
model_data.to_csv(
    "data/model_data.csv",
    index=False
)

print("\nSaved: data/model_data.csv")
