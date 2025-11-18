# Outputs Directory

This directory contains all generated visualizations from the analysis.

## Visualizations Generated

After running `python3 run_analysis.py`, you'll find 13 visualizations:

### Exploratory Data Analysis (6 files)
1. `01_churn_distribution.png` - Churn distribution bar chart and pie chart
2. `02_churn_by_contract.png` - Churn rate by contract type
3. `03_churn_by_payment.png` - Churn rate by payment method
4. `04_numerical_distributions.png` - Feature distributions by churn status
5. `05_correlation_heatmap.png` - Feature correlation matrix
6. `06_churn_by_satisfaction.png` - Churn rate by satisfaction score

### Model Performance (3 files)
7. `07_model_comparison.png` - Model accuracy and ROC-AUC comparison
8. `08_confusion_matrix.png` - Best model confusion matrix
9. `09_feature_importance.png` - Top 10 feature importances

### Customer Segmentation (4 files)
10. `10_elbow_curve.png` - Elbow method for optimal clusters
11. `11_segment_pca.png` - PCA visualization of customer segments
12. `12_segment_heatmap.png` - Normalized segment profiles
13. `13_churn_by_segment.png` - Churn rate by customer segment

## Generate Visualizations

To generate all visualizations:

```bash
python3 run_analysis.py
```

Or run individual components:

```bash
python3 src/eda.py
python3 src/churn_model.py
python3 src/segmentation.py
```
