## Predictive Analytics and Readmission Analysis for Diabetes Management

### 1. Project Overview

This repository implements a **complete machine learning workflow** for diabetes-related healthcare questions, built around two tightly connected problems:

- **Problem 1 – Diabetes Onset Prediction (Classification)**  
  Given clinical measurements (such as glucose, blood pressure, skin thickness, insulin, BMI), we:
  - Handle missing values using **K-Nearest Neighbors (KNN) imputation**.
  - Standardize features for stable training.
  - Train a **Logistic Regression classifier** to predict whether a patient is diabetic or not.
  - Evaluate the model using **accuracy, precision, recall, ROC curve, and AUC**.

- **Problem 2 – Readmission Analysis for Diabetic Patients (Exploratory Analytics)**  
  Using the **UCI Diabetes 130-US hospitals dataset**, we:
  - Study how **HbA1c (A1Cresult)**, **medication changes**, and **primary diagnosis** relate to **hospital readmission**.
  - Perform **bivariate** and **trivariate** analyses using cross-tabulation and visualizations.
  - Extract **clinically meaningful insights** about which combinations of factors increase or decrease readmission risk.

Overall, the project demonstrates:

- How to build a **clean ML pipeline** for a tabular healthcare dataset.
- How to **mathematically understand** Logistic Regression and KNN.
- How to **interpret model performance** using statistical metrics.
- How to connect a **predictive model** with **downstream interpretive analytics** (readmission analysis).

---

### 2. Datasets Used

#### 2.1 Diabetes Prediction Dataset (Pima-style)

This dataset is used for the **Logistic Regression prediction task**. Typical features include:

- `Glucose` – plasma glucose concentration.
- `BloodPressure` – diastolic blood pressure.
- `SkinThickness` – triceps skin fold thickness.
- `Insulin` – 2-hour serum insulin.
- `BMI` – body mass index.
- `Outcome` – target variable: 0 (non-diabetic) or 1 (diabetic).

In the notebook, **zero values** in some physiological measurements are treated as **missing values** and imputed:

- Columns treated as potentially missing when equal to 0:  
  `['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']`.

#### 2.2 Readmission Analysis Dataset (UCI Diabetes 130-US Hospitals)

This dataset is downloaded directly from the UCI repository:

```python
import requests
import zipfile
import io
import pandas as pd

zip_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00296/dataset_diabetes.zip"

response = requests.get(zip_url)
if response.status_code == 200:
    with zipfile.ZipFile(io.BytesIO(response.content)) as thezip:
        with thezip.open('dataset_diabetes/diabetic_data.csv') as myfile:
            df_actual = pd.read_csv(myfile)
else:
    print("Failed to download the file")
```

Key variables used for analysis:

- `A1Cresult` – HbA1c measurement result (`>7`, `>8`, `Norm`, `none`).
- `change` – whether medications were changed during the encounter (`Ch` or `No`).
- `readmitted` – readmission outcome (`<30`, `>30`, `NO`).
- `diag_1` – primary diagnosis code (ICD-9 style).

We derive additional variables such as:

- `A1C_measured` – whether HbA1c was measured (`Measured` vs `Not Measured`).
- `diag_group` – grouping of diagnosis codes into clinical categories (`Diabetes`, `Circulatory`, `Respiratory`, `Other`).

---

### 3. End-to-End ML Pipeline (Problem 1)

This section describes the **concepts and math** behind each step of the diabetes prediction pipeline.

#### 3.1 Handling Missing Values with KNN Imputation

In the notebook, we first mark zeros as missing:

```python
df[['Glucose','BloodPressure','SkinThickness','Insulin','BMI']] = (
    df[['Glucose','BloodPressure','SkinThickness','Insulin','BMI']].replace(0, np.nan)
)
```

Then we use **KNNImputer** with standardization:

```python
from sklearn.preprocessing import StandardScaler
from sklearn.impute import KNNImputer

columns = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']

scaler = StandardScaler()
df_scaled = scaler.fit_transform(df[columns])
df_scaled = pd.DataFrame(df_scaled, columns=columns)

imputer = KNNImputer(n_neighbors=5)
df_scaled_imputed = imputer.fit_transform(df_scaled)
df_scaled_imputed = pd.DataFrame(df_scaled_imputed, columns=columns)

df.update(df_scaled_imputed)
```

**Concept**: KNN imputation replaces each missing value by aggregating the values of its **K nearest neighbors** (here \(K = 5\)) in feature space.

Let:

- \(\mathbf{x}_i \in \mathbb{R}^d\) be the feature vector for patient \(i\).
- Let feature \(j\) be missing for patient \(i\).
- Let \(\mathcal{N}_K(i)\) be the set of indices of the \(K\) closest patients to \(i\) (using Euclidean distance) among those who **have** a value for feature \(j\).

Then the imputed value for feature \(j\) is typically:

\[
\hat{x}_{i,j} = \frac{1}{K} \sum_{k \in \mathcal{N}_K(i)} x_{k,j}
\]

Using standardized features (zero mean, unit variance) before distance computation ensures **all features contribute fairly** and prevents features with large scales from dominating the distance.

#### 3.2 Feature Standardization (Z-Score Scaling)

After imputation, we standardize features:

```python
from sklearn.preprocessing import StandardScaler

features = df.columns.drop('Outcome')
scaler = StandardScaler()
df[features] = scaler.fit_transform(df[features])
```

For a feature \(x\), standardization is:

\[
z = \frac{x - \mu}{\sigma}
\]

where:

- \(\mu\) is the mean of that feature across the training set.
- \(\sigma\) is the standard deviation.

This scaling:

- Stabilizes optimization for **Logistic Regression**.
- Makes the **KNN distance metric** more meaningful.

#### 3.3 Target Encoding to \(-1\) and \(+1\)

The original `Outcome` is 0 or 1. We re-encode it:

```python
df['Outcome'] = df['Outcome'].replace({0: -1, 1: 1})
```

This is mathematically convenient for some formulations of logistic regression and decision rules, as the classifier directly predicts a **sign**:

\[
\hat{y} = \text{sign}(w^\top x + b) \in \{-1, +1\}
\]

#### 3.4 Train–Test Split

We split the dataset into training and testing sets:

```python
from sklearn.model_selection import train_test_split

features = df.columns.drop('Outcome')
X_train, X_test, y_train, y_test = train_test_split(
    df[features],
    df['Outcome'],
    test_size=0.3,
    random_state=0
)
```

- **Training set**: used to learn parameters \((w, b)\).
- **Test set**: held-out data used to estimate **generalization performance**.

---

### 4. Logistic Regression: Concept and Mathematics

#### 4.1 Model Definition

Logistic Regression models the probability that a binary outcome \(Y \in \{0, 1\}\) (or \(-1, +1\)) is 1 given the features \(\mathbf{x} \in \mathbb{R}^d\).

We define a **linear score**:

\[
z = w^\top x + b
\]

and pass it through the **sigmoid function**:

\[
\sigma(z) = \frac{1}{1 + e^{-z}}
\]

So the predicted probability is:

\[
P(Y=1 \mid x) = \hat{p}(x) = \sigma(w^\top x + b)
\]

For the decision:

- If using \(\{0, 1\}\):  
  \(\hat{y} = 1\) if \(\hat{p}(x) \geq 0.5\), else \(\hat{y} = 0\).
- If using \(\{-1, +1\}\):  
  \(\hat{y} = \text{sign}(w^\top x + b)\).

#### 4.2 Loss Function (Binary Cross-Entropy / Log-Loss)

Given a dataset \(\{(x_i, y_i)\}_{i=1}^N\), with \(y_i \in \{0,1\}\), the **logistic loss** is:

\[
L(w, b) = -\frac{1}{N} \sum_{i=1}^N \left[
    y_i \log \hat{p}(x_i) + (1 - y_i) \log (1 - \hat{p}(x_i))
\right]
\]

This loss:

- Penalizes confident wrong predictions heavily.
- Is convex, enabling efficient optimization via gradient descent or similar solvers.

#### 4.3 Class Weights

In the notebook, class weights are currently set to be equal:

```python
class_weights = {-1: 1, 1: 1}
model = LogisticRegression(class_weight=class_weights)
```

In general, if classes are imbalanced, we can up-weight the minority class:

\[
L(w, b) = -\frac{1}{N} \sum_{i=1}^N \left[
    \alpha_{y_i} \left(
        y_i \log \hat{p}(x_i) + (1 - y_i) \log (1 - \hat{p}(x_i))
    \right)
\right]
\]

where \(\alpha_1\) and \(\alpha_0\) are class-specific weights.

#### 4.4 Training and Evaluation Code

The notebook trains the model as follows:

```python
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

# Encode target as -1 / 1
df['Outcome'] = df['Outcome'].replace({0: -1, 1: 1})

features = df.columns.drop('Outcome')
scaler = StandardScaler()
df[features] = scaler.fit_transform(df[features])

X_train, X_test, y_train, y_test = train_test_split(
    df[features], df['Outcome'], test_size=0.3, random_state=0
)

class_weights = {-1: 1, 1: 1}
model = LogisticRegression(class_weight=class_weights)

# Optionally: RandomForest alternative
# model = RandomForestClassifier(n_estimators=200, class_weight=class_weights)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)

print("Accuracy of the Logistic Regression model:", accuracy)
print("Confusion Matrix:\n", conf_matrix)
```

This produces an accuracy of approximately **0.7619 (76.19%)** and a confusion matrix:

\[
\begin{bmatrix}
140 & 17 \\
38 & 36
\end{bmatrix}
\]

where:

- Rows correspond to **true classes**.
- Columns correspond to **predicted classes**.

---

### 5. Evaluation Metrics: Definitions and Interpretation

Using the confusion matrix:

\[
\begin{bmatrix}
TN & FP \\
FN & TP
\end{bmatrix}
\]

we define:

- **True Positive (TP)**: correctly predicted diabetics.
- **True Negative (TN)**: correctly predicted non-diabetics.
- **False Positive (FP)**: non-diabetics incorrectly predicted as diabetics.
- **False Negative (FN)**: diabetics incorrectly predicted as non-diabetics.

#### 5.1 Accuracy

\[
\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}
\]

In our case:

- Accuracy \(\approx 0.7619\) (76.19%).

#### 5.2 Precision

Precision answers: *When the model predicts “diabetic”, how often is it correct?*

\[
\text{Precision} = \frac{TP}{TP + FP}
\]

From the notebook:

- Precision \(\approx 0.6792\) (67.92%).

#### 5.3 Recall (Sensitivity)

Recall answers: *Out of all actual diabetics, how many did we correctly detect?*

\[
\text{Recall} = \frac{TP}{TP + FN}
\]

From the notebook:

- Recall \(\approx 0.4865\) (48.65%).

This indicates that the model **misses a noticeable portion of positive cases** (false negatives).

#### 5.4 ROC Curve and AUC

The **Receiver Operating Characteristic (ROC) Curve** plots:

- x-axis: False Positive Rate \( \text{FPR} = \frac{FP}{FP + TN} \)
- y-axis: True Positive Rate \( \text{TPR} = \frac{TP}{TP + FN} \)

By varying the decision threshold on the predicted probability \(\hat{p}(x)\), we obtain different (FPR, TPR) pairs.

The **Area Under the Curve (AUC)** is:

\[
\text{AUC} = \int_0^1 \text{TPR}(\text{FPR}) \, d(\text{FPR})
\]

An AUC close to 1 means excellent discrimination; around 0.5 means random guessing.

In the notebook:

- ROC AUC \(\approx 0.8362\) (83.62%).

#### 5.5 Code for Metrics and ROC

```python
from sklearn.metrics import precision_score, recall_score, roc_curve, roc_auc_score
import matplotlib.pyplot as plt

precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)

fpr, tpr, thresholds = roc_curve(y_test, model.predict_proba(X_test)[:, 1])
roc_auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])

print("Accuracy:", accuracy)
print("Confusion Matrix:\n", conf_matrix)
print("Precision:", precision)
print("Recall:", recall)
print("ROC AUC:", roc_auc)

plt.figure()
plt.plot(fpr, tpr, color='darkorange', lw=2,
         label='ROC curve (area = %0.2f)' % roc_auc)
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic')
plt.legend(loc="lower right")
plt.show()
```

---

### 6. Readmission Analysis (Problem 2)

The second major component of the project is a **readmission analysis** using the large UCI hospital dataset. Here, the focus is **interpretation and insight**, not model training.

#### 6.1 Derived Variables and Groupings

We first clean and transform key columns:

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df_actual['A1Cresult'] = df_actual['A1Cresult'].fillna('none')

def categorize_diag(diag):
    if diag.startswith('250'):
        return 'Diabetes'
    elif diag.startswith(('390', '459')):
        return 'Circulatory'
    elif diag.startswith(('460', '519')):
        return 'Respiratory'
    else:
        return 'Other'

df_actual['diag_group'] = df_actual['diag_1'].apply(categorize_diag)
```

We also categorize whether HbA1c was measured:

```python
df_actual['A1C_measured'] = df_actual['A1Cresult'].apply(
    lambda x: 'Measured' if x != 'none' else 'Not Measured'
)
```

#### 6.2 Bivariate Analysis: HbA1c vs Medication Change

We compute a cross-tabulation:

```python
a1c_med_change = pd.crosstab(
    df_actual['A1Cresult'],
    df_actual['change'],
    normalize='index'
)
print("\nA1Cresult vs Medication Change:\n", a1c_med_change)
```

Mathematically, for row category \(a\) (e.g., `A1Cresult = ">7"`) and column category \(c\) (e.g., `change = "Ch"`):

\[
P(\text{change} = c \mid A1Cresult = a) =
\frac{\text{count}(A1Cresult=a, \, change=c)}{\sum_{c'} \text{count}(A1Cresult=a, \, change=c')}
\]

This shows **conditional probabilities** of medication changes given each HbA1c category.

#### 6.3 Bivariate Analysis: HbA1c Measurement vs Medication Change and Readmission

Similarly:

```python
a1c_measured_med_change = pd.crosstab(
    df_actual['A1C_measured'],
    df_actual['change'],
    normalize='index'
)

a1c_measured_read = pd.crosstab(
    df_actual['A1C_measured'],
    df_actual['readmitted'],
    normalize='index'
)

print("\nA1C Measured vs Medication Change:\n", a1c_measured_med_change)
print("\nA1C Measured vs Readmission:\n", a1c_measured_read)
```

From the printed probabilities, we can interpret:

- Whether **measuring HbA1c** is associated with **higher/lower medication change rates**.
- Whether **measuring HbA1c** is associated with **higher/lower readmission probabilities**.

#### 6.4 Trivariate Analysis: HbA1c Measurement × Diagnosis Group × Readmission

We go one step further by conditioning on **both** HbA1c measurement and diagnosis group:

```python
a1c_measured_read_diag = pd.crosstab(
    [df_actual['A1C_measured'], df_actual['diag_group']],
    df_actual['readmitted'],
    normalize='index'
)
print("\nA1C Measured vs Readmission stratified by Primary Diagnosis:\n",
      a1c_measured_read_diag)
```

Conceptually, for a combination \((m, d)\), where:

- \(m\) is in `{'Measured', 'Not Measured'}`.
- \(d\) is a diagnosis group (e.g., `Diabetes`).

we estimate:

\[
P(\text{readmitted} = r \mid A1C\_measured = m, \, diag\_group = d)
\]

This reveals patterns like:

- For **diabetes-related diagnoses**, does **measuring HbA1c** associate with a reduced rate of early readmissions (`<30`)?
- Are **circulatory** or **respiratory** groups more sensitive to medication changes?

These **conditional probability tables** can be further visualized as **heatmaps** or **clustered bar plots** using `matplotlib` or `seaborn` for clearer communication.

---

### 7. Key Findings (from the Current Notebook)

From the current implementation:

- **Logistic Regression model** for diabetes prediction:
  - **Accuracy**: ~76.19%.
  - **Precision**: ~67.92%.
  - **Recall**: ~48.65%.
  - **ROC AUC**: ~83.62%.
- These metrics suggest:
  - The model is **reasonably good at ranking patients** (high AUC).
  - It has **moderate precision**, but recall indicates that some diabetic patients are missed.

From readmission analysis (based on the shown cross-tabs):

- **HbA1c measurement** and **medication changes** show systematic differences in readmission probabilities.
- For some diagnosis groups, **measured HbA1c** aligns with **different readmission distributions** (`<30`, `>30`, `NO`) compared to unmeasured ones.
- This supports clinical intuition that:
  - **Monitoring HbA1c and managing medications** can be critical in reducing readmissions.
  - **Primary diagnosis context** (e.g., diabetes vs circulatory diseases) modifies this relationship.

---

### 8. How to Run This Project

Because this repository centers around a Jupyter notebook (`Predictive_Analytics_and_Readmission_Analysis_for_Diabetes_Management.ipynb`), the recommended way to run it is:

#### 8.1 Local Jupyter Environment

- **Step 1 – Create environment and install dependencies**

```bash
python -m venv env
env\Scripts\activate  # On Windows

pip install numpy pandas scikit-learn matplotlib seaborn requests jupyter
```

- **Step 2 – Launch Jupyter**

```bash
jupyter notebook
```

- **Step 3 – Open the notebook**
  - Open `Predictive_Analytics_and_Readmission_Analysis_for_Diabetes_Management.ipynb`.
  - Run cells sequentially to:
    - Perform KNN imputation.
    - Train logistic regression.
    - Compute and plot metrics.
    - Download and analyze the UCI readmission dataset.

#### 8.2 Google Colab (Alternative)

- Upload the notebook to **Google Colab**.
- Ensure internet access is enabled (for downloading the UCI dataset via `requests`).
- Run all cells; outputs and plots will display inline.

---

### 9. Technologies and Libraries

- **Language**: Python
- **Core Libraries**:
  - `pandas` – data manipulation and cleaning.
  - `numpy` – numerical operations.
  - `scikit-learn` – KNN imputation, Logistic Regression, train–test split, evaluation metrics.
  - `matplotlib`, `seaborn` – visualizations (ROC curves, bar plots, heatmaps).
  - `requests`, `zipfile`, `io` – downloading and extracting the UCI dataset.

---

### 10. Possible Extensions and Future Work

- **Modeling enhancements**:
  - Add **Random Forests** or **Gradient Boosting (e.g., XGBoost, LightGBM)** for potentially higher predictive performance.
  - Explore **regularization** in Logistic Regression (L1/L2, elastic net) and hyperparameter tuning.
  - Use **calibration curves** to check probability calibration for clinical decision thresholds.
- **Readmission modeling**:
  - Turn the readmission problem into a **supervised learning task**:
    - Predict readmission within 30 days vs not.
    - Incorporate time-series or sequence information (multiple encounters per patient).
  - Try **survival analysis / time-to-event models**.
- **Deployment/UX**:
  - Wrap the trained model in a simple **API** (e.g., FastAPI/Flask).
  - Build a **dashboard** showing predicted risk and readmission analytics for clinicians.

---

### 11. License

This project is licensed under the **MIT License**. See the `LICENSE` file for details (if present).

---

### 12. Author

- **Author**: Abhijeet Naha – Data Science & Machine Learning Enthusiast  
- **GitHub**: [`abhijeetnaha0605`](https://github.com/abhijeetnaha0605)  
- **LinkedIn**: [`Abhijeet Naha`](https://www.linkedin.com/in/abhijeet-naha-739535232/)

---

### 13. Summary – Current Problem Being Solved

- **Clinical Question 1**: *Can we predict diabetes from basic clinical measurements in a robust and interpretable way?*  
  - Answer: We use **KNN imputation** + **standardization** + **Logistic Regression**, achieving **76% accuracy** and **0.84 ROC AUC**.

- **Clinical Question 2**: *How do HbA1c measurement, medication changes, and diagnosis groups relate to hospital readmission in diabetic patients?*  
  - Answer: We conduct **bivariate and trivariate analyses** using the UCI dataset, quantifying how different combinations of factors influence readmission probabilities.

Together, these analyses form a **machine learning project for diabetes management** that combines **predictive modeling** with **interpretive readmission analytics** to inform data-driven healthcare decisions.

