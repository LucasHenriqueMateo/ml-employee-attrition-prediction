# HR Employee Attrition Prediction

Binary classification of employee turnover using five supervised learning models on IBM HR Analytics data, with a full comparison across Logistic Regression, Random Forest, Deep Learning, Gradient Boosting, and SVM.

---

## Key Results

| Model | Accuracy | Precision (Attrition) | Recall (Attrition) | F1 (Attrition) |
|---|---|---|---|---|
| Logistic Regression | 89.67% | 0.68 | 0.40 | 0.50 |
| Random Forest | 86.96% | 0.50 | 0.08 | 0.14 |
| Deep Learning (3×500) | 86.14% | 0.44 | 0.38 | 0.40 |
| Gradient Boosting | 88.59% | 0.64 | 0.29 | 0.40 |
| **SVM (RBF kernel)** | **89.95%** | **0.87** | **0.27** | **0.41** |

> Test set: 368 samples (25% split) — 320 retained, 48 attrited.

---

## Highlights

- **Overtime is the single strongest predictor of attrition** (correlation: +0.246), more than twice as strong as any other variable — companies that want to reduce turnover should treat excessive overtime as a leading indicator, not a trailing one.

- **SVM with RBF kernel delivered the best overall accuracy at 89.95%** and the highest precision for the attrition class (0.87), meaning when it flags someone as likely to leave, it is right 87% of the time — making it the most actionable model for targeted HR interventions.

- **Every model struggles to recall attrition cases**, with recall scores ranging from 0.08 (Random Forest) to 0.40 (Logistic Regression), reflecting the class imbalance in the dataset (~16% attrition rate). Any production use of these models would benefit from oversampling or threshold tuning.

- **Seniority and income are strong protective factors**: TotalWorkingYears (−0.171), MonthlyIncome (−0.160), and JobLevel (−0.169) all carry significant negative correlations with attrition — employees with longer tenure and higher compensation are substantially less likely to leave.

- **Distance from home increases attrition risk** (correlation: +0.078) — a modest but actionable signal that supports flexible work policies or commuting benefits as retention levers.

- **Logistic Regression outperforms Random Forest and Deep Learning on this dataset** in terms of F1 for the attrition class (0.50 vs. 0.14 and 0.40), demonstrating that linear decision boundaries can be more effective than complex models when working with small, imbalanced tabular data.

---

## Notebook Structure

| Section | Description |
|---|---|
| Business Case | Context on hiring costs: avg. $7,645 per hire, 52-day fill time |
| Data Import | Kaggle API download, zip extraction, CSV load (1,470 rows × 35 columns) |
| Data Analysis | Null heatmap, distribution histograms, correlation heatmap, attrition breakdown by age, job role, marital status, job level, and KDE plots for distance/tenure variables |
| Preprocessing | Binary encoding of Attrition/OverTime/Over18, drop of 4 irrelevant columns, OneHotEncoding of 6 categorical features, MinMaxScaler normalization → 50 features |
| Logistic Regression | Train/test split (75/25), model training, confusion matrix, classification report |
| Random Forest | Default RandomForestClassifier, confusion matrix, classification report |
| Deep Learning | Sequential model (3×Dense 500, ReLU + sigmoid output), 100 epochs, loss and accuracy curves |
| Gradient Boosting | GradientBoostingClassifier (n=100, lr=0.1, depth=3), confusion matrix, classification report |
| SVM | SVC with RBF kernel (C=1.0, gamma=scale), confusion matrix, classification report |
| Results & Conclusions | Model comparison summary, correlation ranking of attrition drivers, retention strategy recommendations |

---

## Stack

pandas · numpy · scikit-learn · tensorflow / keras · seaborn · matplotlib

---

## How to Run

1. Create a new Kaggle notebook and attach the dataset **HR Analytics** (`swatitale/hranalytics`) via *Add Data*.
2. The notebook downloads the dataset programmatically via `kaggle datasets download -d swatitale/hranalytics` — ensure the Kaggle API token is active in the environment.
3. Set the CSV path to `/kaggle/working/WA_Fn-UseC_-HR-Employee-Attrition.csv` (matches the extracted filename).
4. Run all cells in order — total runtime is approximately 3–5 minutes including Deep Learning training (100 epochs).

---

## Data Source

[https://www.kaggle.com/datasets/swatitale/hranalytics](https://www.kaggle.com/datasets/swatitale/hranalytics)
