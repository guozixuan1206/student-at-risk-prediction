
import pandas as pd

# Load registration and course information
registration = pd.read_csv(
    "data/studentRegistration.csv"
)

courses = pd.read_csv("data/courses.csv")

# Inspect registration data
print("\n=== REGISTRATION DATA ===")
print(registration.head())

print("\nShape:")
print(registration.shape)

print("\nColumns:")
print(registration.columns.tolist())

print("\nMissing values:")
print(registration.isnull().sum())

# Check duplicate student-course keys
keys = [
    "code_module",
    "code_presentation",
    "id_student"
]

print("\nDuplicate student-course keys:")
print(registration.duplicated(keys).sum())

# Calculate course midterm
courses["cutoff_day"] = (
    courses["module_presentation_length"] / 2
)

# Add midterm information to registration
registration = registration.merge(
    courses[
        [
            "code_module",
            "code_presentation",
            "cutoff_day"
        ]
    ],
    on=["code_module", "code_presentation"],
    how="left",
    validate="many_to_one"
)

# Students who withdrew before or at midterm
withdrawn_before_midterm = (
    registration["date_unregistration"].notna()
    & (
        registration["date_unregistration"]
        <= registration["cutoff_day"]
    )
)

# Students who registered after midterm
registered_after_midterm = (
    registration["date_registration"].notna()
    & (
        registration["date_registration"]
        > registration["cutoff_day"]
    )
)

print("\nWithdrawn by midterm:")
print(withdrawn_before_midterm.sum())

print("\nRegistered after midterm:")
print(registered_after_midterm.sum())

print("\nStill registered at midterm:")
print(
    (
        ~withdrawn_before_midterm
        & ~registered_after_midterm
    ).sum()
)

# Check how many registration records match our features
features = pd.read_csv("data/final_features.csv")

matched = features.merge(
    registration[keys],
    on=keys,
    how="left",
    indicator=True
)

print("\nRegistration matching results:")
print(matched["_merge"].value_counts())
