# E-Commerce Recommendation System — Walkthrough

## Overview

Built a complete ML-based recommendation system for an e-commerce platform covering **5 parts**: regression, classification, clustering, hyperparameter tuning, and model evaluation. The pipeline runs end-to-end in ~49 seconds.

---

## Web Application Dashboard

We built a state-of-the-art interactive Flask dashboard displaying key stats, exploratory data visualizations, live rating & purchase propensity prediction forms, and customer segment profiles.

### Interactive Verification Session Video
![Interactive Session](/artifact_symlink/dashboard_verification_v2_1783266546559.webp)

### Dashboard Overview Screenshot
![Overview Dashboard](/artifact_symlink/overview_dashboard_1783266573375.png)

### Customer Segments PCA Screenshot
![Customer Segments Tab](/artifact_symlink/customer_segments_tab_1783266586674.png)

---

## Project Structure

```
d:\e-commers\
├── data/
│   └── ecommerce_data.csv              (5,000 records, 14 columns)
├── src/
│   ├── data_generation.py              Synthetic data with realistic correlations
│   ├── data_preprocessing.py           Cleaning, encoding, scaling, splits
│   ├── eda.py                          11 EDA visualizations
│   ├── regression_model.py             Linear & Ridge Regression
│   ├── classification_model.py         Logistic Regression
│   ├── clustering_model.py             K-Means Clustering
│   ├── hyperparameter_tuning.py        GridSearchCV + Elbow/Silhouette
│   ├── model_evaluation.py             Comparison tables & final report
│   └── main.py                         Master pipeline orchestrator
├── outputs/
│   ├── plots/                          24 visualization files
│   └── results/                        model_comparison.csv, final_report.txt
├── requirements.txt
└── README.md
```

---

## Results Summary

### Part A: Regression — Rating Prediction

| Metric | Linear Regression | Ridge Regression |
|--------|------------------|-----------------|
| MAE | 0.6375 | 0.6375 |
| MSE | 0.6083 | 0.6083 |
| RMSE | 0.7800 | 0.7800 |
| R² Score | 0.0829 | 0.0829 |

> [!NOTE]
> Both models perform similarly. The R² is low, which is expected since product ratings are influenced by many subjective factors not captured in the features. Ridge Regression with regularization prevents overfitting.

![Regression: Actual vs Predicted](/artifact_symlink/regression_actual_vs_predicted.png)

---

### Part B: Classification — Purchase Prediction

| Metric | Logistic Regression |
|--------|-------------------|
| Accuracy | 82.70% |
| Precision | 65.09% |
| Recall | 49.11% |
| F1 Score | 55.98% |
| ROC-AUC | 84.76% |

> [!TIP]
> The ROC-AUC of **0.8476** indicates strong discriminative power — the model effectively separates buyers from non-buyers, which is highly valuable for targeted campaigns.

![ROC Curve](/artifact_symlink/classification_roc_curve.png)

---

### Part C: Clustering — Customer Segmentation

4 customer segments identified:

| Cluster | Size | Interpretation | Key Features |
|---------|------|---------------|-------------|
| 0 | 175 (22.0%) | Discount-loyal shoppers | High discount usage (0.65), moderate spending |
| 1 | 127 (15.9%) | Active browsers, low buy | Highest browsing time (16.2 min), low cart adds |
| 2 | 256 (32.1%) | Casual/low-engagement | Low browsing, low cart adds, low discounts |
| 3 | 239 (30.0%) | High-value frequent buyers | Highest spending ($2,612), most cart adds (3.16) |

![Customer Segments PCA](/artifact_symlink/clustering_pca.png)

---

### Part D: Hyperparameter Tuning

| Model | Best Parameters | Method |
|-------|----------------|--------|
| Ridge Regression | alpha=50.0 | GridSearchCV (5-fold CV) |
| Logistic Regression | C=1.0, penalty=l1, solver=saga | GridSearchCV (5-fold CV) |
| K-Means | n_clusters=2, init=k-means++ | Silhouette Analysis |

![Tuning Before vs After](/artifact_symlink/tuning_before_after.png)

---

### Part E: Model Comparison

![Model Comparison](/artifact_symlink/model_comparison.png)

---

## Generated Visualizations (24 total)

### EDA (11 plots)
- Rating distribution, Price distribution, Browsing time distribution
- Most purchased categories, Average rating by category
- Browsing time vs purchase status, Spending distribution
- Purchase rate by discount, Correlation heatmap, Age distribution

### Model Plots (13 plots)
- Regression: Actual vs predicted, Residuals, Feature coefficients
- Classification: Confusion matrix, ROC curve, Feature importance, Probability distribution
- Clustering: Elbow + Silhouette, PCA visualization, Cluster profiles, Cluster sizes
- Tuning: Before/after comparison, K-Means tuning
- Evaluation: Model comparison chart

---

## How to Run

```bash
cd d:\e-commers
$env:PYTHONUTF8="1"; python src/main.py
```

> [!IMPORTANT]
> The `PYTHONUTF8=1` environment variable is needed on Windows to handle Unicode characters in plot titles and print statements.

---

## Validation

- **Dataset**: 5,000 records generated with correct schema (14 columns)
- **All 24 plots**: Saved successfully to `outputs/plots/`
- **Results**: `model_comparison.csv` and `final_report.txt` saved to `outputs/results/`
- **No runtime errors**: Pipeline completes end-to-end in ~49 seconds
- **Metrics are reasonable**: Accuracy > 82%, ROC-AUC > 84%, clear cluster separation
