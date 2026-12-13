
import pandas as pd

# Load student information
df = pd.read_csv("data/studentInfo.csv")

# Display the first five rows
print("First 5 rows:")
print(df.head())

# Check dataset size
print("\nDataset shape:")
print(df.shape)

# Check final result distribution
print("\nFinal result distribution:")
print(df["final_result"].value_counts())

# Define at-risk students
df["at_risk"] = df["final_result"].isin(
    ["Fail", "Withdrawn"]
).astype(int)

# Count at-risk students
print("\nAt-risk distribution:")
print(df["at_risk"].value_counts())


# Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# Check duplicate student-course records
print("\nDuplicate student-course records:")
print(df.duplicated(
    subset=["code_module", "code_presentation", "id_student"]
).sum())

# Check data types
print("\nData types:")
print(df.dtypes)

# Check at-risk percentages
print("\nAt-risk percentages:")
print(df["at_risk"].value_counts(normalize=True) * 100)
