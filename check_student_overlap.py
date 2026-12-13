
import pandas as pd
from sklearn.model_selection import train_test_split

data = pd.read_csv("data/model_data.csv")

# Count unique students
print("Total student-course records:", len(data))
print("Unique students:", data["id_student"].nunique())

# Count students appearing more than once
student_counts = data["id_student"].value_counts()

print("\nStudents with multiple records:")
print((student_counts > 1).sum())

print("\nMaximum records for one student:")
print(student_counts.max())

# Reproduce the earlier 80/20 split
train_idx, test_idx = train_test_split(
    data.index,
    test_size=0.2,
    random_state=42,
    stratify=data["at_risk"]
)

train_students = set(data.loc[train_idx, "id_student"])
test_students = set(data.loc[test_idx, "id_student"])

overlap = train_students.intersection(test_students)

print("\nStudents appearing in both train and test:")
print(len(overlap))

print("\nTest records belonging to overlapping students:")
print(
    data.loc[test_idx, "id_student"].isin(overlap).sum()
)
