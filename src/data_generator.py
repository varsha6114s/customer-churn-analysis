"""
Generate synthetic customer activity data for churn analysis
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

np.random.seed(42)

def generate_customer_data(n_customers=10000):
    """Generate synthetic customer dataset with realistic patterns"""
    
    print(f"Generating data for {n_customers} customers...")
    
    # Customer demographics
    customer_ids = [f"CUST_{i:06d}" for i in range(1, n_customers + 1)]
    
    # Account age (days since signup)
    account_age = np.random.exponential(scale=365, size=n_customers).astype(int)
    account_age = np.clip(account_age, 30, 2000)
    
    # Monthly charges
    monthly_charges = np.random.gamma(shape=2, scale=30, size=n_customers)
    monthly_charges = np.clip(monthly_charges, 10, 200)
    
    # Total charges (account_age * monthly_charges with some variation)
    total_charges = (account_age / 30) * monthly_charges * np.random.uniform(0.8, 1.2, n_customers)
    
    # Contract type
    contract_type = np.random.choice(['Month-to-Month', 'One Year', 'Two Year'], 
                                    size=n_customers, p=[0.5, 0.3, 0.2])
    
    # Payment method
    payment_method = np.random.choice(['Electronic Check', 'Credit Card', 'Bank Transfer', 'Mailed Check'],
                                     size=n_customers, p=[0.35, 0.30, 0.25, 0.10])
    
    # Service usage metrics
    login_frequency = np.random.poisson(lam=15, size=n_customers)  # logins per month
    session_duration = np.random.gamma(shape=2, scale=20, size=n_customers)  # minutes
    feature_usage_score = np.random.beta(a=2, b=5, size=n_customers) * 100  # 0-100 score
    
    # Support interactions
    support_tickets = np.random.poisson(lam=2, size=n_customers)
    
    # Customer satisfaction (1-5 scale)
    satisfaction_score = np.random.choice([1, 2, 3, 4, 5], size=n_customers, 
                                         p=[0.05, 0.10, 0.25, 0.40, 0.20])
    
    # Engagement metrics
    days_since_last_login = np.random.exponential(scale=5, size=n_customers).astype(int)
    days_since_last_login = np.clip(days_since_last_login, 0, 90)
    
    # Create churn based on realistic factors
    churn_probability = np.zeros(n_customers)
    
    # Factors increasing churn
    churn_probability += (contract_type == 'Month-to-Month') * 0.3
    churn_probability += (payment_method == 'Electronic Check') * 0.15
    churn_probability += (support_tickets > 3) * 0.2
    churn_probability += (satisfaction_score <= 2) * 0.25
    churn_probability += (days_since_last_login > 30) * 0.3
    churn_probability += (login_frequency < 5) * 0.2
    churn_probability += (feature_usage_score < 30) * 0.15
    churn_probability += (account_age < 90) * 0.1
    
    # Factors decreasing churn
    churn_probability -= (contract_type == 'Two Year') * 0.25
    churn_probability -= (satisfaction_score >= 4) * 0.15
    churn_probability -= (account_age > 730) * 0.1
    
    # Normalize and add randomness
    churn_probability = np.clip(churn_probability, 0, 1)
    churn = (np.random.random(n_customers) < churn_probability).astype(int)
    
    # Create DataFrame
    df = pd.DataFrame({
        'customer_id': customer_ids,
        'account_age_days': account_age,
        'monthly_charges': monthly_charges.round(2),
        'total_charges': total_charges.round(2),
        'contract_type': contract_type,
        'payment_method': payment_method,
        'login_frequency': login_frequency,
        'session_duration_avg': session_duration.round(2),
        'feature_usage_score': feature_usage_score.round(2),
        'support_tickets': support_tickets,
        'satisfaction_score': satisfaction_score,
        'days_since_last_login': days_since_last_login,
        'churn': churn
    })
    
    return df

def main():
    """Generate and save customer data"""
    
    # Create directories
    os.makedirs('data', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    os.makedirs('outputs', exist_ok=True)
    
    # Generate data
    df = generate_customer_data(n_customers=10000)
    
    # Save to CSV
    output_path = 'data/customer_data.csv'
    df.to_csv(output_path, index=False)
    
    print(f"\n✓ Data generated successfully!")
    print(f"✓ Saved to: {output_path}")
    print(f"\nDataset shape: {df.shape}")
    print(f"Churn rate: {df['churn'].mean():.2%}")
    print(f"\nFirst few rows:")
    print(df.head())
    print(f"\nData types:")
    print(df.dtypes)

if __name__ == "__main__":
    main()
