"""
Customer Segmentation using Clustering
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import joblib

def load_data():
    """Load customer data"""
    return pd.read_csv('data/customer_data.csv')

def prepare_clustering_features(df):
    """Prepare features for clustering"""
    print("Preparing features for clustering...")
    
    # Select relevant features for segmentation
    clustering_features = [
        'account_age_days',
        'monthly_charges',
        'total_charges',
        'login_frequency',
        'session_duration_avg',
        'feature_usage_score',
        'support_tickets',
        'satisfaction_score',
        'days_since_last_login'
    ]
    
    X = df[clustering_features].copy()
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Save scaler
    joblib.dump(scaler, 'models/clustering_scaler.joblib')
    
    return X_scaled, clustering_features

def find_optimal_clusters(X_scaled):
    """Find optimal number of clusters using elbow method"""
    print("\nFinding optimal number of clusters...")
    
    inertias = []
    silhouette_scores = []
    K_range = range(2, 11)
    
    for k in K_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X_scaled)
        inertias.append(kmeans.inertia_)
    
    # Plot elbow curve
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(K_range, inertias, 'bo-', linewidth=2, markersize=8)
    ax.set_xlabel('Number of Clusters (k)', fontsize=12)
    ax.set_ylabel('Inertia', fontsize=12)
    ax.set_title('Elbow Method for Optimal k', fontsize=14, fontweight='bold')
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('outputs/10_elbow_curve.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: 10_elbow_curve.png")
    plt.close()
    
    return 4  # Based on typical elbow point

def perform_clustering(X_scaled, n_clusters=4):
    """Perform K-means clustering"""
    print(f"\nPerforming K-means clustering with {n_clusters} clusters...")
    
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_scaled)
    
    # Save model
    joblib.dump(kmeans, 'models/kmeans_model.joblib')
    
    return clusters, kmeans

def analyze_segments(df, clusters):
    """Analyze customer segments"""
    print("\n" + "=" * 80)
    print("CUSTOMER SEGMENT ANALYSIS")
    print("=" * 80)
    
    df_analysis = df.copy()
    df_analysis['segment'] = clusters
    
    # Segment sizes
    print("\nSegment Sizes:")
    segment_sizes = df_analysis['segment'].value_counts().sort_index()
    for seg, count in segment_sizes.items():
        pct = count / len(df_analysis) * 100
        print(f"  Segment {seg}: {count} customers ({pct:.1f}%)")
    
    # Churn rate by segment
    print("\nChurn Rate by Segment:")
    churn_by_segment = df_analysis.groupby('segment')['churn'].agg(['sum', 'count', 'mean'])
    churn_by_segment.columns = ['churned', 'total', 'churn_rate']
    for seg in churn_by_segment.index:
        rate = churn_by_segment.loc[seg, 'churn_rate']
        print(f"  Segment {seg}: {rate:.2%}")
    
    # Segment characteristics
    print("\nSegment Characteristics (Averages):")
    segment_features = [
        'account_age_days', 'monthly_charges', 'login_frequency',
        'feature_usage_score', 'satisfaction_score', 'days_since_last_login'
    ]
    
    segment_profiles = df_analysis.groupby('segment')[segment_features].mean()
    print(segment_profiles.round(2))
    
    return df_analysis, segment_profiles

def create_segment_visualizations(df_analysis, X_scaled):
    """Create segmentation visualizations"""
    print("\n" + "=" * 80)
    print("GENERATING SEGMENTATION VISUALIZATIONS")
    print("=" * 80)
    
    # 1. PCA visualization
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Colored by segment
    scatter1 = axes[0].scatter(X_pca[:, 0], X_pca[:, 1], 
                               c=df_analysis['segment'], cmap='viridis',
                               alpha=0.6, s=30)
    axes[0].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)')
    axes[0].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
    axes[0].set_title('Customer Segments (PCA)', fontweight='bold')
    plt.colorbar(scatter1, ax=axes[0], label='Segment')
    
    # Colored by churn
    scatter2 = axes[1].scatter(X_pca[:, 0], X_pca[:, 1], 
                               c=df_analysis['churn'], cmap='RdYlGn_r',
                               alpha=0.6, s=30)
    axes[1].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)')
    axes[1].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
    axes[1].set_title('Churn Distribution (PCA)', fontweight='bold')
    plt.colorbar(scatter2, ax=axes[1], label='Churn')
    
    plt.tight_layout()
    plt.savefig('outputs/11_segment_pca.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: 11_segment_pca.png")
    plt.close()

    # 2. Segment characteristics heatmap
    fig, ax = plt.subplots(figsize=(12, 8))
    
    segment_features = [
        'account_age_days', 'monthly_charges', 'login_frequency',
        'feature_usage_score', 'satisfaction_score', 'days_since_last_login', 'churn'
    ]
    
    segment_profiles = df_analysis.groupby('segment')[segment_features].mean()
    
    # Normalize for better visualization
    segment_profiles_norm = (segment_profiles - segment_profiles.min()) / (segment_profiles.max() - segment_profiles.min())
    
    sns.heatmap(segment_profiles_norm.T, annot=True, fmt='.2f', cmap='YlOrRd',
                cbar_kws={"shrink": 0.8}, ax=ax)
    ax.set_xlabel('Segment', fontsize=12)
    ax.set_ylabel('Feature', fontsize=12)
    ax.set_title('Normalized Segment Profiles', fontsize=14, fontweight='bold', pad=20)
    ax.set_yticklabels([f.replace('_', ' ').title() for f in segment_features], rotation=0)
    
    plt.tight_layout()
    plt.savefig('outputs/12_segment_heatmap.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: 12_segment_heatmap.png")
    plt.close()
    
    # 3. Churn rate by segment
    fig, ax = plt.subplots(figsize=(10, 6))
    
    churn_by_segment = df_analysis.groupby('segment')['churn'].mean().sort_values(ascending=False)
    colors = ['#e74c3c' if x > 0.3 else '#f39c12' if x > 0.2 else '#2ecc71' 
              for x in churn_by_segment.values]
    
    churn_by_segment.plot(kind='bar', ax=ax, color=colors)
    ax.set_title('Churn Rate by Customer Segment', fontsize=14, fontweight='bold')
    ax.set_xlabel('Segment', fontsize=12)
    ax.set_ylabel('Churn Rate', fontsize=12)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    
    for i, v in enumerate(churn_by_segment.values):
        ax.text(i, v + 0.01, f'{v:.2%}', ha='center', va='bottom', fontweight='bold')
    
    ax.axhline(y=df_analysis['churn'].mean(), color='black', linestyle='--', 
               linewidth=2, label=f'Overall Avg: {df_analysis["churn"].mean():.2%}')
    ax.legend()
    
    plt.tight_layout()
    plt.savefig('outputs/13_churn_by_segment.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: 13_churn_by_segment.png")
    plt.close()

def generate_segment_recommendations(df_analysis):
    """Generate actionable recommendations for each segment"""
    print("\n" + "=" * 80)
    print("SEGMENT-SPECIFIC RECOMMENDATIONS")
    print("=" * 80)
    
    recommendations = {}
    
    for segment in sorted(df_analysis['segment'].unique()):
        segment_data = df_analysis[df_analysis['segment'] == segment]
        
        churn_rate = segment_data['churn'].mean()
        avg_satisfaction = segment_data['satisfaction_score'].mean()
        avg_usage = segment_data['feature_usage_score'].mean()
        avg_login = segment_data['login_frequency'].mean()
        
        print(f"\n--- SEGMENT {segment} ---")
        print(f"Size: {len(segment_data)} customers ({len(segment_data)/len(df_analysis)*100:.1f}%)")
        print(f"Churn Rate: {churn_rate:.2%}")
        
        # Generate recommendations based on segment characteristics
        recs = []
        
        if churn_rate > 0.3:
            recs.append("🔴 HIGH RISK - Immediate intervention required")
            recs.append("• Assign dedicated account managers")
            recs.append("• Offer retention discounts or incentives")
        elif churn_rate > 0.2:
            recs.append("🟡 MEDIUM RISK - Proactive engagement needed")
            recs.append("• Increase touchpoints and communication")
        else:
            recs.append("🟢 LOW RISK - Focus on upselling opportunities")
        
        if avg_satisfaction < 3:
            recs.append("• Conduct satisfaction surveys and address pain points")
            recs.append("• Improve customer support response times")
        
        if avg_usage < 40:
            recs.append("• Provide onboarding and training sessions")
            recs.append("• Send feature highlight emails")
        
        if avg_login < 10:
            recs.append("• Implement re-engagement campaigns")
            recs.append("• Send personalized content and updates")
        
        recommendations[segment] = recs
        
        print("\nRecommendations:")
        for rec in recs:
            print(f"  {rec}")
    
    return recommendations

def main():
    """Run complete segmentation analysis"""
    print("\n" + "=" * 80)
    print("CUSTOMER SEGMENTATION ANALYSIS")
    print("=" * 80)
    
    # Load data
    df = load_data()
    
    # Prepare features
    X_scaled, feature_names = prepare_clustering_features(df)
    
    # Find optimal clusters
    optimal_k = find_optimal_clusters(X_scaled)
    
    # Perform clustering
    clusters, kmeans = perform_clustering(X_scaled, n_clusters=optimal_k)
    
    # Analyze segments
    df_analysis, segment_profiles = analyze_segments(df, clusters)
    
    # Create visualizations
    create_segment_visualizations(df_analysis, X_scaled)
    
    # Generate recommendations
    recommendations = generate_segment_recommendations(df_analysis)
    
    # Save segmented data
    df_analysis.to_csv('data/customer_data_segmented.csv', index=False)
    print(f"\n✓ Segmented data saved to: data/customer_data_segmented.csv")
    
    print("\n" + "=" * 80)
    print("✓ SEGMENTATION ANALYSIS COMPLETED SUCCESSFULLY!")
    print("=" * 80)

if __name__ == "__main__":
    main()
