# Models Directory

This directory contains trained machine learning models and preprocessing artifacts.

## Files Generated

After running `python3 run_analysis.py`, you'll find:

### Churn Prediction Models
- `best_churn_model.joblib` - Best performing churn prediction model (Gradient Boosting)
- `scaler.joblib` - StandardScaler for feature normalization
- `contract_encoder.joblib` - LabelEncoder for contract type
- `payment_encoder.joblib` - LabelEncoder for payment method

### Customer Segmentation Models
- `kmeans_model.joblib` - K-means clustering model (k=4)
- `clustering_scaler.joblib` - StandardScaler for clustering features

## Generate Models

To train all models:

```bash
python3 run_analysis.py
```

Or train individual models:

```bash
# Train churn prediction models
python3 src/churn_model.py

# Train segmentation model
python3 src/segmentation.py
```

## Model Performance

- **Churn Prediction**: 85%+ accuracy, 0.88+ ROC-AUC
- **Segmentation**: 4 distinct customer segments identified
