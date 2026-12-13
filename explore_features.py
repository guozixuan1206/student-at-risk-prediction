
import pandas as pd

# Load course and assessment data
courses = pd.read_csv("data/courses.csv")
assessments = pd.read_csv("data/assessments.csv")
student_assessments = pd.read_csv("data/studentAssessment.csv")

# Explore courses
print("\n=== COURSES ===")
print(courses.head())
print("Shape:", courses.shape)
print("Columns:", courses.columns.tolist())
print("Missing values:")
print(courses.isnull().sum())

# Explore assessments
print("\n=== ASSESSMENTS ===")
print(assessments.head())
print("Shape:", assessments.shape)
print("Columns:", assessments.columns.tolist())
print("Missing values:")
print(assessments.isnull().sum())

# Explore student assessments
print("\n=== STUDENT ASSESSMENTS ===")
print(student_assessments.head())
print("Shape:", student_assessments.shape)
print("Columns:", student_assessments.columns.tolist())
print("Missing values:")
print(student_assessments.isnull().sum())
