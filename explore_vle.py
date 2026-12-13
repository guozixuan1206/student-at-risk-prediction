
import pandas as pd

# Load VLE datasets
student_vle = pd.read_csv("data/studentVle.csv")
vle = pd.read_csv("data/vle.csv")

# Explore student VLE activity
print("\n=== STUDENT VLE ===")
print(student_vle.head())
print("Shape:", student_vle.shape)
print("Columns:", student_vle.columns.tolist())

print("\nMissing values:")
print(student_vle.isnull().sum())

# Explore VLE resources
print("\n=== VLE RESOURCES ===")
print(vle.head())
print("Shape:", vle.shape)
print("Columns:", vle.columns.tolist())

print("\nMissing values:")
print(vle.isnull().sum())

# Identify available activity types
print("\n=== ACTIVITY TYPES ===")
print(vle["activity_type"].value_counts())

# Check activity date range
print("\n=== ACTIVITY DATE RANGE ===")
print("Earliest day:", student_vle["date"].min())
print("Latest day:", student_vle["date"].max())

# Check number of unique students
print("\nUnique students:")
print(student_vle["id_student"].nunique())
