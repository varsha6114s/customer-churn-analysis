"""
Exploratory Data Analysis for Customer Churn
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

def load_data():
    """Load customer data"""
    return pd.read_csv('data/customer_data.csv')

def basic_statistics(df):
    """Generate basic statistics"""
    print("=" * 80)
    print("BASIC STATISTICS")
    print("=" * 80)
    print(f"\nDataset shape: {df.shape}")
    print(f"Total customers: {len(df)}")
    print(f"Churned customers: {df['churn'].sum()}")
    print(f"Churn rate: {df['churn'].mean():.2%}")
    print(f"\nMissing values:\n{df.isnull().sum()}")
    print(f"\nNumerical features summary:")
    print(df.describe())
    
def analyze_churn_by_features(df):
    """Analyze churn rates by different features"""
    print("\n" + "=" * 80)
    print("CHURN ANALYSIS BY FEATURES")
    print("=" * 80)
    
    # Categorical features
    categorical_features = ['contract_type', 'payment_method', 'satisfaction_score']
    
    for feature in categorical_features:
        print(f"\n{feature.upper()}:")
        churn_by_feature = df.groupby(feature)['churn'].agg(['sum', 'count', 'mean'])
        churn_by_feature.columns = ['churned', 'total', 'churn_rate']
        churn_by_feature['churn_rate'] = churn_by_feature['churn_rate'].apply(lambda x: f"{x:.2%}")
        print(churn_by_feature)

def create_visualizations(df):
    """Create comprehensive visualizations"""
    print("\n" + "=" * 80)
    print("GENERATING VISUALIZATIONS")
    print("=" * 80)
    
    os.makedirs('outputs', exist_ok=True)
    
    # 1. Churn distribution
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    df['churn'].value_counts().plot(kind='bar', ax=axes[0], color=['#2ecc71', '#e74c3c'])
    axes[0].set_title('Churn Distribution', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Churn (0=No, 1=Yes)')
    axes[0].set_ylabel('Count')
    axes[0].set_xticklabels(['Retained', 'Churned'], rotation=0)
    
    churn_pct = df['churn'].value_counts(normalize=True)
    axes[1].pie(churn_pct, labels=['Retained', 'Churned'], autopct='%1.1f%%',
                colors=['#2ecc71', '#e74c3c'], startangle=90)
    axes[1].set_title('Churn Percentage', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('outputs/01_churn_distribution.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: 01_churn_distribution.png")
    plt.close()
    
    # 2. Churn by contract type
    fig, ax = plt.subplots(figsize=(10, 6))
    churn_contract = df.groupby('contract_type')['churn'].mean().sort_values(ascending=False)
    churn_contract.plot(kind='bar', ax=ax, color='#3498db')
    ax.set_title('Churn Rate by Contract Type', fontsize=14, fontweight='bold')
    ax.set_xlabel('Contract Type')
    ax.set_ylabel('Churn Rate')
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
    for i, v in enumerate(churn_contract):
        ax.text(i, v + 0.01, f'{v:.2%}', ha='center', va='bottom')
    plt.tight_layout()
    plt.savefig('outputs/02_churn_by_contract.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: 02_churn_by_contract.png")
    plt.close()

    # 3. Churn by payment method
    fig, ax = plt.subplots(figsize=(10, 6))
    churn_payment = df.groupby('payment_method')['churn'].mean().sort_values(ascending=False)
    churn_payment.plot(kind='bar', ax=ax, color='#e67e22')
    ax.set_title('Churn Rate by Payment Method', fontsize=14, fontweight='bold')
    ax.set_xlabel('Payment Method')
    ax.set_ylabel('Churn Rate')
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
    for i, v in enumerate(churn_payment):
        ax.text(i, v + 0.01, f'{v:.2%}', ha='center', va='bottom')
    plt.tight_layout()
    plt.savefig('outputs/03_churn_by_payment.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: 03_churn_by_payment.png")
    plt.close()
    
    # 4. Numerical features distribution by churn
    numerical_features = ['monthly_charges', 'account_age_days', 'login_frequency', 
                         'feature_usage_score', 'days_since_last_login']
    
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()
    
    for idx, feature in enumerate(numerical_features):
        df[df['churn'] == 0][feature].hist(bins=30, alpha=0.6, label='Retained', 
                                            ax=axes[idx], color='#2ecc71')
        df[df['churn'] == 1][feature].hist(bins=30, alpha=0.6, label='Churned', 
                                            ax=axes[idx], color='#e74c3c')
        axes[idx].set_title(f'{feature.replace("_", " ").title()}', fontweight='bold')
        axes[idx].set_xlabel(feature.replace("_", " ").title())
        axes[idx].set_ylabel('Frequency')
        axes[idx].legend()
    
    axes[-1].axis('off')
    plt.tight_layout()
    plt.savefig('outputs/04_numerical_distributions.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: 04_numerical_distributions.png")
    plt.close()
    
    # 5. Correlation heatmap
    fig, ax = plt.subplots(figsize=(12, 10))
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    correlation = df[numerical_cols].corr()
    sns.heatmap(correlation, annot=True, fmt='.2f', cmap='coolwarm', center=0,
                square=True, linewidths=1, ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title('Feature Correlation Heatmap', fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig('outputs/05_correlation_heatmap.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: 05_correlation_heatmap.png")
    plt.close()
    
    # 6. Satisfaction score vs churn
    fig, ax = plt.subplots(figsize=(10, 6))
    satisfaction_churn = df.groupby('satisfaction_score')['churn'].mean()
    satisfaction_churn.plot(kind='bar', ax=ax, color='#9b59b6')
    ax.set_title('Churn Rate by Satisfaction Score', fontsize=14, fontweight='bold')
    ax.set_xlabel('Satisfaction Score')
    ax.set_ylabel('Churn Rate')
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    for i, v in enumerate(satisfaction_churn):
        ax.text(i, v + 0.01, f'{v:.2%}', ha='center', va='bottom')
    plt.tight_layout()
    plt.savefig('outputs/06_churn_by_satisfaction.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: 06_churn_by_satisfaction.png")
    plt.close()

def main():
    """Run complete EDA"""
    print("\n" + "=" * 80)
    print("CUSTOMER CHURN - EXPLORATORY DATA ANALYSIS")
    print("=" * 80)
    
    # Load data
    df = load_data()
    
    # Run analyses
    basic_statistics(df)
    analyze_churn_by_features(df)
    create_visualizations(df)
    
    print("\n" + "=" * 80)
    print("✓ EDA COMPLETED SUCCESSFULLY!")
    print("=" * 80)
    print("\nAll visualizations saved to 'outputs/' directory")

if __name__ == "__main__":
    main()
