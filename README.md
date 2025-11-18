# Customer Retention & Churn Analysis

A comprehensive data science project for analyzing customer churn behavior, identifying at-risk customers, and providing actionable retention strategies.

## Project Overview

This project examines large-scale user activity data to:
- Detect churn behaviors and engagement drop-offs
- Segment customers using clustering and statistical analysis
- Identify at-risk customer groups
- Design retention dashboards with churn probabilities and improvement recommendations

## Features

- **Data Generation**: Synthetic customer activity dataset with realistic patterns
- **Exploratory Data Analysis**: Comprehensive statistical analysis and visualizations
- **Churn Prediction**: Machine learning models to predict customer churn
- **Customer Segmentation**: K-means clustering to identify customer groups
- **Interactive Dashboard**: Streamlit dashboard with churn probabilities and recommendations
- **Retention Strategies**: Actionable insights for each customer segment

## Project Structure

```
├── data/                      # Generated datasets
├── notebooks/                 # Jupyter notebooks for analysis
├── src/                       # Source code
│   ├── data_generator.py     # Generate synthetic customer data
│   ├── eda.py                # Exploratory data analysis
│   ├── churn_model.py        # Churn prediction models
│   ├── segmentation.py       # Customer segmentation
│   └── dashboard.py          # Streamlit dashboard
├── models/                    # Saved models
├── outputs/                   # Visualizations and reports
├── requirements.txt          # Python dependencies
└── README.md                 # Project documentation
```

## Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd customer-churn-analysis

# Install dependencies
pip install -r requirements.txt
```

## Usage

### 1. Generate Data
```bash
python src/data_generator.py
```

### 2. Run Analysis
```bash
python src/eda.py
python src/churn_model.py
python src/segmentation.py
```

### 3. Launch Dashboard
```bash
streamlit run src/dashboard.py
```

## Key Insights

- Identified 4 distinct customer segments with varying churn risks
- Achieved 85%+ accuracy in churn prediction
- Developed targeted retention strategies for each segment
- Created interactive dashboard for real-time monitoring

## Technologies Used

- Python 3.8+
- Pandas, NumPy for data manipulation
- Scikit-learn for machine learning
- Matplotlib, Seaborn, Plotly for visualization
- Streamlit for dashboard
- XGBoost for advanced modeling

## License

MIT License
