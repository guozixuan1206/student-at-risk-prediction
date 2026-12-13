# Predicting At-Risk Students After an Early Assessment

## 1. Project Overview

This project investigates whether machine learning can identify
at-risk students before the end of a course using the Open University
Learning Analytics Dataset (OULAD).

The problem is formulated as binary classification:

- At-risk (1): Fail or Withdrawn
- Not at-risk (0): Pass or Distinction

The objective is to support early academic intervention using
assessment performance, online learning engagement, student
background, and course information.

## 2. Project Status

The core experimental implementation is complete.

Completed features:

- Data exploration and preprocessing
- Course-specific midterm cutoff
- Assessment feature engineering
- Online learning engagement and forum activity features
- Binary classification target construction
- SMOTE for class imbalance
- Comparison of five machine learning classifiers
- Repeated 10-fold stratified group cross-validation
- Performance evaluation and statistical summaries
- Automated result visualization

The final experiment contains 1,250 model evaluations.

## 3. Dataset

This project uses the Open University Learning Analytics Dataset
(OULAD).

Dataset source:
https://analyse.kmi.open.ac.uk/open_dataset

The original dataset contains 32,593 student-course records.
After excluding early withdrawals and late registrations,
24,599 records remain for midterm prediction.

The final modeling dataset contains 18 input features.

Download the dataset and place the following seven CSV files
inside a directory named data/:

- assessments.csv
- courses.csv
- studentAssessment.csv
- studentInfo.csv
- studentRegistration.csv
- studentVle.csv
- vle.csv

The raw dataset is not included in this repository because of
its size. The studentVle.csv file alone is approximately 433 MB
on the development machine.

## 4. Project Structure

### Core implementation

| File | Description |
| --- | --- |
| build_features.py | Extracts assessment features before the midterm cutoff |
| build_vle_features.py | Extracts learning engagement and forum activity features |
| merge_features.py | Combines assessment and engagement features |
| prepare_model_data.py | Filters eligible students and prepares modeling data |
| run_final_experiment.py | Runs the final repeated cross-validation experiment |
| visualize_results.py | Generates four performance comparison charts |

### Data exploration

| File | Description |
| --- | --- |
| explore_data.py | Examines student information and target distribution |
| explore_features.py | Examines course and assessment data |
| explore_registration.py | Examines registration and withdrawal records |
| explore_vle.py | Examines online learning activity |

### Testing and preliminary experiments

| File | Description |
| --- | --- |
| check_ml_libraries.py | Checks machine learning library imports |
| check_student_overlap.py | Investigates student overlap in an initial data split |
| check_group_cv.py | Verifies student separation in grouped cross-validation |
| train_logistic_regression.py | Initial logistic regression experiment |
| compare_models.py | Preliminary five-model comparison |
| cross_validation.py | Preliminary single-trial cross-validation |
| inspect_svm.py | Investigates abnormal SVM ROC-AUC results |
| test_svm_fix.py | Tests SVM decision scores for ROC-AUC calculation |

The preliminary scripts are retained to document the development
and testing process. The final results are produced by
run_final_experiment.py.

### Output directories

- data/: Raw and generated datasets (excluded from Git)
- results/: Final experimental results
- figures/: Performance comparison charts

## 5. Installation

The project was developed using Python 3.12.10 on macOS.

Clone the repository:

    git clone https://github.com/guozixuan1206/student-at-risk-prediction.git
    cd student-at-risk-prediction

Create a virtual environment:

    python3 -m venv .venv
    source .venv/bin/activate

Install the dependencies:

    python -m pip install -r requirements.txt

On macOS, XGBoost may require the OpenMP runtime:

    brew install libomp

Verify the machine learning libraries:

    python check_ml_libraries.py

## 6. Running the Project

Run all commands from the project root directory.

### Step 1: Prepare the dataset

Create the data directory and download the seven original
OULAD CSV files into it.

    mkdir -p data

### Step 2: Generate features

    python build_features.py
    python build_vle_features.py
    python merge_features.py
    python prepare_model_data.py

Expected output:

    data/model_data.csv

The expected modeling dataset contains 24,599 records and
20 columns, including the target and student identifier.

### Step 3: Verify grouped cross-validation

    python check_group_cv.py

The expected student overlap between training and testing
sets is zero for every fold.

### Step 4: Run the final experiment

    python run_final_experiment.py

The experiment uses:

- Logistic Regression
- Gaussian Naive Bayes
- Support Vector Machine
- Random Forest
- XGBoost

The evaluation consists of 25 repeated trials, each containing
10 stratified group cross-validation folds.

Preprocessing and SMOTE are applied within the training pipeline.
Student IDs are used for grouping rather than prediction.

The full experiment took approximately 56 minutes on the
development machine. Runtime may vary across computers.

The script supports resuming from previously saved results.
If the included results are already complete, the script skips
completed evaluations.

To reproduce training from scratch, first back up the results
directory and move cv_results_25trials.csv out of that directory.

### Step 5: Generate visualizations

    python visualize_results.py

This step can also be executed directly using the saved results,
without downloading the dataset or retraining the models.

Expected outputs:

- figures/overall_comparison.png
- figures/f1_comparison.png
- figures/roc_auc_comparison.png
- figures/precision_recall_tradeoff.png

## 7. Experimental Results

The following values are mean performance scores across
25 trial-level averages.

| Model | Precision | Recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.7049 | 0.7449 | 0.7242 | 0.8618 |
| Gaussian Naive Bayes | 0.5781 | 0.7456 | 0.6512 | 0.7845 |
| Random Forest | 0.7979 | 0.7026 | 0.7471 | 0.8822 |
| SVM | 0.7721 | 0.7378 | 0.7545 | 0.8812 |
| XGBoost | 0.8055 | 0.6982 | 0.7479 | 0.8831 |

SVM achieved the highest mean F1 score, while XGBoost
achieved the highest mean precision and ROC-AUC.

Naive Bayes achieved the highest mean recall but had
substantially lower precision.

These results illustrate the trade-off between identifying
at-risk students and minimizing false alarms.

### Overall performance

![Overall comparison](figures/overall_comparison.png)

### F1 comparison

![F1 comparison](figures/f1_comparison.png)

### ROC-AUC comparison

![ROC-AUC comparison](figures/roc_auc_comparison.png)

### Precision-recall trade-off

![Precision-recall trade-off](figures/precision_recall_tradeoff.png)

The error bars represent standard deviations across trial-level
mean scores, not confidence intervals.

## 8. Testing and Validation

| Test | Expected result | Observed result |
| --- | --- | --- |
| Library imports | All required libraries import successfully | Passed |
| Modeling dataset size | 24,599 eligible records | Passed |
| Grouped cross-validation | Zero student overlap | Passed |
| Model execution | All five classifiers complete evaluation | Passed |
| Final evaluation count | 1,250 model evaluations | Passed |
| Duplicate evaluation keys | No duplicate trial-fold-model combinations | Passed during final experiment |
| Trial summary | 125 records | Passed |
| Final summary | Five model records | Passed |
| Visualization | Four PNG charts generated | Passed |

The final experiment includes assertions to verify student
separation, evaluation count, and duplicate evaluation keys.

The visualization script was also successfully rerun after
restoring the project files on December 12, 2026.

## 9. Bug Status and Limitations

During preliminary experiments, some SVM ROC-AUC scores
were unexpectedly low when using calibrated probabilities.
The final implementation uses the SVM decision_function()
for ROC-AUC evaluation, which resolved the observed abnormal
scores. The exact underlying cause was not established.

No blocking runtime errors were observed in the completed
final experiment or the latest visualization test.

Known limitations:

- Online clicks are indirect indicators of student engagement.
- Forum clicks do not directly measure forum contributions.
- Assessment score availability by the cutoff is assumed.
- SMOTE after one-hot encoding may generate fractional
  categorical indicator values.
- Extensive hyperparameter tuning was not performed.
- External validation on new student cohorts was not performed.
- Statistical significance between model performances was
  not established.
- Resume functionality does not verify whether the saved
  results were produced using an identical configuration.

## 10. Future Work

Potential improvements include:

- Feature importance and feature ablation analysis
- Hyperparameter optimization
- SMOTENC for mixed numerical and categorical features
- Temporal and external validation
- Fairness evaluation across student groups
- Decision threshold optimization for academic intervention

## 11. Conclusion

The experimental results suggest that assessment performance
and online learning engagement can support early student
risk prediction.

Different classifiers offer different advantages. SVM provides
the highest observed F1 score, while XGBoost provides the
highest observed ROC-AUC and precision.

The appropriate model depends on the objectives of the
early-warning system.

