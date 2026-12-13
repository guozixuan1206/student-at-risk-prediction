
import pandas as pd

results = pd.read_csv("data/cv_results.csv")

# Select SVM results only
svm_results = results[
    results["Model"] == "SVM"
].copy()

print("=== SVM RESULTS BY FOLD ===")

print(
    svm_results[
        ["Trial", "Fold", "Precision",
         "Recall", "F1", "ROC-AUC"]
    ].round(4).to_string(index=False)
)

print("\n=== SVM SUMMARY ===")
print(
    svm_results[
        ["Precision", "Recall", "F1", "ROC-AUC"]
    ].describe().round(4)
)

print("\n=== FOLDS WITH ROC-AUC BELOW 0.5 ===")
print(
    svm_results.loc[
        svm_results["ROC-AUC"] < 0.5,
        ["Fold", "F1", "ROC-AUC"]
    ].round(4).to_string(index=False)
)
