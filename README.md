Adult Census Income Prediction
Overview
Binary classification project predicting whether a person earns >$50K/year or ≤$50K/year based on 1994 U.S. Census demographic and work-related data. Four algorithms were trained and compared: Decision Tree, Random Forest, KNN, and SVM.
Goal: Help a policy research group understand income inequality by identifying which factors most strongly predict high income — and determine which modeling approach performs best on real, messy human data.
Dataset
Source: UCI Adult Census Income Dataset
Records: 32,561 (cleaned to 30,139 after removing missing values and duplicates)
Target: income — <=50K (75.1%) vs >50K (24.9%)
Columns Used
Table
Feature	Type	Notes
age	Numeric	17–90 years
workclass	Categorical	Private, Self-emp, Government, etc.
education.num	Numeric	1–16 (higher = more education)
marital.status	Categorical	Married, Single, Divorced, etc.
occupation	Categorical	Tech-support, Sales, Exec-managerial, etc.
relationship	Categorical	Husband, Wife, Own-child, etc.
race	Categorical	White, Black, Asian, etc.
sex	Binary	Male / Female
hours.per.week	Numeric	1–99 hours
has_capital_gain	Binary	Engineered from capital.gain (0 vs >0)
has_capital_loss	Binary	Engineered from capital.loss (0 vs >0)
native.country.grouped	Categorical	US / Mexico / Philippines / Other
Dropped columns:
fnlwgt — statistical sampling weight, not a personal attribute
education — redundant with education.num
capital.gain / capital.loss — replaced by engineered binary features
native.country — 41 unique countries grouped to 4 categories
Data Cleaning & Preprocessing
Table
Step	Action	Reason
Missing values	Replaced "?" with NaN, dropped rows	"?" disguised missing data in workclass, occupation, native.country
Duplicates	Removed 24 duplicate rows	Prevents model memorization
Feature engineering	Created has_capital_gain and has_capital_loss	Raw columns were 90% zeros with extreme outliers; binary form is cleaner
Country grouping	Grouped 41 countries → US, Mexico, Philippines, Other	Prevents 40 near-empty dummy columns (dimensionality explosion)
Encoding	One-Hot Encoding with drop_first=True	Converts text to numbers while avoiding dummy variable trap
Scaling	StandardScaler (fit on train only)	Essential for KNN and SVM; puts all features on same scale
Stratified split	80/20 train-test with stratify=y	Preserves 75%/25% income ratio in both sets
Model Results
Table
Model	Accuracy	Precision	Recall	F1 Score
Decision Tree	79.0%	57.9%	57.4%	57.6%
Random Forest	82.3%	65.8%	60.1%	62.8%
KNN	82.0%	64.4%	61.8%	63.0%
SVM	84.1%	71.9%	59.2%	65.0%
Why Accuracy Alone Is Misleading
A "dumb" model predicting <=50K for everyone scores 75.1% accuracy (the majority class). Decision Tree only beats this by ~4%, proving that accuracy is not enough for imbalanced data. Precision, Recall, and F1 tell the real story.
Recommendation: SVM
SVM is the best-performing model for this task:
Highest accuracy (84.1%) — most reliable overall
Highest precision (71.9%) — when it flags someone as a high earner, it's right 7 out of 10 times
Highest F1 (65.0%) — best balance of precision and recall
Lowest false positives (347) — minimizes misclassifying low earners as high earners
Trade-off: SVM has slightly lower recall (59.2%) than KNN (61.8%). If the priority is catching every possible high earner (e.g., targeted outreach), KNN becomes the better choice.
Key Insights from the Data
Table
Finding	Interpretation
Education matters	High earners average ~11.6 years of education vs ~9.6 for low earners
Age gap	High earners are ~7.5 years older on average (career progression)
Capital gains signal	People with any capital gains are 3× more likely to earn >$50K (62.8% vs 21.4%)
Hours worked	High earners work ~6 more hours per week on average
Key Learnings
Table
Challenge	Lesson Applied: 

"?" as missing values	Always inspect unique values — don't trust isnull().sum() blindly
fnlwgt inclusion	Understand what each column represents before modeling
41 unique countries	Group rare categories to prevent sparse dummy columns
Skewed numeric features (capital.gain)	Binary engineering can outperform raw outliers
Class imbalance (75% / 25%)	Use stratified splits and evaluate with F1, not just accuracy
Mixed feature scales	Scale before training distance-based models (KNN, SVM)
Redundant columns (education + education.num)	Drop one to avoid multicollinearity

Requirements:
plain
pandas
numpy
scikit-learn
matplotlib

How to Run:
Load dataset from the provided URL
Clean "?" values → NaN → drop rows
Drop fnlwgt, education, capital.gain, capital.loss, native.country
Engineer has_capital_gain, has_capital_loss, native.country.grouped
Encode categoricals with pd.get_dummies(drop_first=True)
Stratified train-test split (80/20)
Scale with StandardScaler (fit on train only)
Train 4 models, evaluate with Accuracy, Precision, Recall, F1
Compare and recommend best model


Zawyar: Built as a step-by-step ML workflow project covering full pipeline from raw data to model recommendation.
