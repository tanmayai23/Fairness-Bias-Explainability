# Model Fairness, Bias and Explainability Analysis

## Project Title

**Fairness, Bias and Explainability Analysis for Customer Churn Classification Model**

---

## Project Overview

This project analyzes the fairness, bias, and explainability of a customer churn classification model.  
The main objective is to understand how the model makes predictions, identify which features influence churn prediction, check whether the model behaves differently across customer groups, and propose practical mitigation steps.

The analysis uses:

- Feature importance
- SHAP explainability
- Local prediction explanations
- Group-level fairness checks
- Bias gap analysis
- Mitigation recommendations

---

## Goal

Analyze model fairness, bias, and explainability for a supervised churn classification model using interpretation techniques such as SHAP and group fairness evaluation.

---

## Requirements Covered

This project satisfies the following requirements:

- Compute feature importances
- Use SHAP for global explanations
- Use SHAP for local explanations
- Check bias across sensitive or business-relevant groups
- Compute fairness metrics across groups
- Identify possible bias risks
- Propose practical mitigation steps
- Provide a notebook with interpretation plots and analysis
- Provide a short write-up describing bias checks and mitigation recommendations

---

## Dataset

The project uses the **Telco Customer Churn dataset**.

### Target Variable

| Column | Description |
|---|---|
| `Churn` | Whether the customer left the telecom company |

The target variable is encoded as:

| Original Value | Encoded Value |
|---|---:|
| No | 0 |
| Yes | 1 |

---

## Model Used

The analysis is performed on the best churn classification model from the previous supervised classification project.

If the saved model is available, the notebook loads the existing model.  
If the saved model is not available, the notebook retrains a reproducible Logistic Regression baseline model.

The model pipeline includes:

- Data preprocessing
- Numerical feature scaling
- Categorical feature encoding
- Classification model

---

## Project Structure

```text
model-fairness-explainability/
│
├── 02_explainability_fairness.ipynb
├── explainability_fairness_report.docx
├── churn_model.pkl
├── README.md
└── data/
    └── telco_churn.csv
```

---

## Technologies Used

- Python
- Jupyter Notebook
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- SHAP
- Joblib

---

## Main Analysis Sections

### 1. Data Loading and Preprocessing

The notebook loads the Telco Customer Churn dataset and applies preprocessing steps required for model interpretation.

Main preprocessing steps include:

- Dropping unnecessary identifier columns
- Converting `TotalCharges` to numeric format
- Handling missing values
- Encoding the target variable
- Separating features and target
- Identifying categorical and numerical columns
- Applying preprocessing through a machine learning pipeline

---

### 2. Model Loading or Retraining

The notebook first attempts to load a previously saved churn model.

If the saved model is not available, it trains a Logistic Regression model so that the fairness and explainability analysis remains reproducible.

---

### 3. Feature Importance Analysis

Feature importance is computed to understand which variables have the strongest influence on model predictions.

Depending on the model type, feature importance can be calculated using:

- Logistic Regression coefficients
- Tree-based feature importances
- Permutation importance

The notebook displays the top most important features using a feature importance plot.

---

## Explainability Analysis

### Global Explainability

Global explainability explains how the model behaves across many customers.

The notebook uses SHAP summary plots to show:

- Which features are most influential overall
- Which features increase churn probability
- Which features decrease churn probability
- How feature values affect prediction direction

---

### Local Explainability

Local explainability explains one individual prediction.

The notebook includes a SHAP local explanation for a selected customer.  
This helps understand why the model predicted a particular churn probability for that customer.

The local explanation includes:

- Actual churn value
- Predicted churn probability
- Top positive feature contributions
- Top negative feature contributions
- SHAP waterfall plot or force plot

---

## Expected Important Features

For churn prediction, the following features are commonly expected to strongly influence customer churn:

- Contract type
- Tenure
- Monthly charges
- Total charges
- Internet service
- Online security
- Tech support
- Payment method

Customers with month-to-month contracts, shorter tenure, higher monthly charges, electronic check payment, and lack of support or security services often show higher churn risk.

---

## Fairness and Bias Analysis

The fairness audit checks whether the model performs differently across customer groups.

### Sensitive or Business-Relevant Groups Checked

The notebook checks fairness across the following groups where available:

- `gender`
- `SeniorCitizen`
- `Partner`
- `Dependents`
- `Contract`
- `PaymentMethod`
- `InternetService`

---

## Fairness Metrics Used

For each group, the notebook computes:

| Metric | Meaning |
|---|---|
| Sample Size | Number of customers in the group |
| Actual Churn Rate | Real churn rate for that group |
| Predicted Churn Rate | Percentage of customers predicted as churn |
| Accuracy | Overall correct predictions for the group |
| Precision | Correct churn predictions among predicted churners |
| Recall / TPR | Actual churners correctly identified |
| F1 Score | Balance between precision and recall |
| False Positive Rate | Non-churners incorrectly predicted as churn |
| False Negative Rate | Churners incorrectly predicted as non-churn |
| ROC-AUC | Model discrimination ability for the group |

---

## Bias Gap Analysis

The notebook calculates fairness gaps by comparing the best and worst group performance for important metrics.

Bias gaps are checked for:

- Predicted churn rate
- Recall / TPR
- False positive rate
- False negative rate
- F1 score
- ROC-AUC

A large gap may indicate that the model performs unevenly across groups.

---

## Bias Risk Interpretation

A model may show potential bias if:

- One group has much lower recall than another group
- One group has a much higher false negative rate
- One group has a much higher false positive rate
- Predicted churn rates differ strongly from actual churn rates
- Some groups have very small sample sizes, making metrics unstable

In churn prediction, false negatives are especially important because they represent customers who are likely to churn but are not identified by the model.

---

## Mitigation Recommendations

The project proposes the following practical mitigation steps:

### 1. Data Review

Check whether sensitive or business-relevant groups are underrepresented or have different missing-value patterns.

### 2. Feature Review

Avoid directly using sensitive attributes for final prediction unless required.  
However, keep them available for fairness auditing.

### 3. Threshold Tuning

Adjust the classification threshold to improve recall for groups with high false negative rates.

### 4. Rebalancing

Use class weighting, oversampling, undersampling, or stratified sampling if churn cases are underrepresented.

### 5. Group-Aware Validation

Report model performance separately for important customer groups before deployment.

### 6. Model Comparison

Compare models not only using F1 Score and ROC-AUC, but also using fairness gaps.

### 7. Calibration

Calibrate predicted probabilities so churn risk scores are more reliable and interpretable.

### 8. Monitoring

Track fairness metrics regularly after deployment because customer behavior and service plans can change over time.

### 9. Human Review

Use the model as decision support for retention campaigns, not as the only decision-maker.

---

## How to Run the Project

### Step 1: Install Required Libraries

```bash
pip install pandas numpy matplotlib scikit-learn shap joblib notebook
```

### Step 2: Open Jupyter Notebook

```bash
jupyter notebook
```

### Step 3: Run the Notebook

Open and run:

```text
02_explainability_fairness.ipynb
```

Run all cells from top to bottom.

---

## Notebook Outputs

The notebook generates:

- Model performance metrics
- Feature importance table
- Feature importance plot
- SHAP summary plot
- SHAP local explanation plot
- Group fairness metrics table
- Bias gap table
- Fairness gap visualization
- Mitigation recommendations

---

## Deliverables

| File | Description |
|---|---|
| `02_explainability_fairness.ipynb` | Notebook containing explainability and fairness analysis |
| `explainability_fairness_report.docx` | Short report describing bias checks and mitigation recommendations |
| `README.md` | Project documentation |

---

## Final Conclusion

This project provides a complete workflow for analyzing fairness, bias, and explainability in a customer churn classification model.

Feature importance and SHAP explain which variables drive model predictions globally and locally.  
Group-level fairness checks help identify whether the model performs differently across customer groups.  
Before deployment, the recommended approach is to choose a model and threshold that balance predictive performance with fairness, especially by reducing false negatives for underperforming groups.

---

## Author

**Tanmay Kala**

---

## License

This project is created for academic and learning purposes.
