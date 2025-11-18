# Quick Start Guide

## 🚀 Get Started in 3 Steps

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Run Complete Analysis
```bash
python3 run_analysis.py
```

This will:
- Generate 10,000 synthetic customer records
- Perform exploratory data analysis
- Train 3 machine learning models (Logistic Regression, Random Forest, Gradient Boosting)
- Create customer segments using K-means clustering
- Generate 13 visualization outputs
- Save trained models

### Step 3: Launch Interactive Dashboard
```bash
streamlit run src/dashboard.py
```

The dashboard will open in your browser at `http://localhost:8501`

## 📊 What You'll Get

### Visualizations (outputs/ directory)
1. Churn distribution and percentages
2. Churn rate by contract type
3. Churn rate by payment method
4. Numerical feature distributions
5. Feature correlation heatmap
6. Churn by satisfaction score
7. Model performance comparison
8. Confusion matrix
9. Feature importance
10. Elbow curve for clustering
11. Customer segments (PCA visualization)
12. Segment profile heatmap
13. Churn rate by segment

### Models (models/ directory)
- Best churn prediction model
- Feature scalers
- Label encoders
- K-means clustering model

### Data (data/ directory)
- customer_data.csv - Original dataset
- customer_data_segmented.csv - With segment labels

## 🎯 Key Features

### 1. Churn Prediction
- 85%+ accuracy in predicting customer churn
- Multiple ML algorithms compared
- Feature importance analysis

### 2. Customer Segmentation
- 4 distinct customer segments identified
- Risk levels assigned to each segment
- Targeted retention strategies

### 3. Interactive Dashboard
- Real-time churn probability calculator
- Segment analysis and comparison
- Actionable recommendations
- Visual insights and metrics

## 📈 Key Insights from Analysis

- **Overall Churn Rate**: ~26.5%
- **Highest Risk**: Month-to-month contracts (42% churn)
- **Lowest Risk**: Two-year contracts (3.7% churn)
- **Critical Factor**: Customer satisfaction score strongly correlates with churn
- **4 Customer Segments**: Each with unique characteristics and retention strategies

## 🔧 Run Individual Components

```bash
# Generate data only
python3 src/data_generator.py

# Run EDA only
python3 src/eda.py

# Train models only
python3 src/churn_model.py

# Run segmentation only
python3 src/segmentation.py
```

## 💡 Next Steps

1. Explore the visualizations in `outputs/` directory
2. Review the trained models in `models/` directory
3. Customize the dashboard in `src/dashboard.py`
4. Adjust parameters in data generation for different scenarios
5. Add your own features or models

## 🐛 Troubleshooting

**Issue**: Module not found errors
**Solution**: Make sure all dependencies are installed: `pip install -r requirements.txt`

**Issue**: Dashboard won't start
**Solution**: Check if port 8501 is available or specify a different port: `streamlit run src/dashboard.py --server.port 8502`

**Issue**: No visualizations generated
**Solution**: Ensure the `outputs/` directory exists and you have write permissions

## 📚 Learn More

- Check `README.md` for detailed project documentation
- Review individual Python files for implementation details
- Explore the dashboard for interactive analysis
