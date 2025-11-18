"""
Churn Prediction Model Training and Evaluation
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score,
                            roc_curve, precision_recall_curve, accuracy_score)
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except:
    XGBOOST_AVAILABLE = False
import joblib
import os

def load_and_preprocess_data():
    """Load and preprocess data for modeling"""
    print("Loading data...")
    df = pd.read_csv('data/customer_data.csv')
    
    # Separate features and target
    X = df.drop(['customer_id', 'churn'], axis=1)
    y = df['churn']
    
    # Encode categorical variables
    le_contract = LabelEncoder()
    le_payment = LabelEncoder()
    
    X['contract_type_encoded'] = le_contract.fit_transform(X['contract_type'])
    X['payment_method_encoded'] = le_payment.fit_transform(X['payment_method'])
    
    # Drop original categorical columns
    X = X.drop(['contract_type', 'payment_method'], axis=1)
    
    # Save encoders
    joblib.dump(le_contract, 'models/contract_encoder.joblib')
    joblib.dump(le_payment, 'models/payment_encoder.joblib')
    
    print(f"Features shape: {X.shape}")
    print(f"Target distribution:\n{y.value_counts()}")
    
    return X, y, df

def train_models(X_train, X_test, y_train, y_test):
    """Train multiple models and compare performance"""
    print("\n" + "=" * 80)
    print("TRAINING MODELS")
    print("=" * 80)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Save scaler
    joblib.dump(scaler, 'models/scaler.joblib')
    
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42)
    }
    
    if XGBOOST_AVAILABLE:
        models['XGBoost'] = XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss')
    
    results = {}
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        
        # Train model
        if name == 'Logistic Regression':
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Evaluate
        accuracy = accuracy_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        
        results[name] = {
            'model': model,
            'accuracy': accuracy,
            'roc_auc': roc_auc,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba
        }
        
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  ROC-AUC: {roc_auc:.4f}")
    
    return results, scaler

def evaluate_best_model(results, y_test, X_test, feature_names):
    """Evaluate and save the best model"""
    print("\n" + "=" * 80)
    print("MODEL EVALUATION")
    print("=" * 80)
    
    # Find best model by ROC-AUC
    best_model_name = max(results, key=lambda x: results[x]['roc_auc'])
    best_result = results[best_model_name]
    
    print(f"\nBest Model: {best_model_name}")
    print(f"ROC-AUC Score: {best_result['roc_auc']:.4f}")
    print(f"Accuracy: {best_result['accuracy']:.4f}")
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_test, best_result['y_pred'], 
                               target_names=['Retained', 'Churned']))
    
    # Save best model
    joblib.dump(best_result['model'], 'models/best_churn_model.joblib')
    print(f"\n✓ Best model saved to: models/best_churn_model.joblib")
    
    return best_model_name, best_result

def create_model_visualizations(results, y_test, feature_names):
    """Create model performance visualizations"""
    print("\n" + "=" * 80)
    print("GENERATING MODEL VISUALIZATIONS")
    print("=" * 80)
    
    # 1. Model comparison
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    model_names = list(results.keys())
    accuracies = [results[m]['accuracy'] for m in model_names]
    roc_aucs = [results[m]['roc_auc'] for m in model_names]
    
    x = np.arange(len(model_names))
    width = 0.35
    
    axes[0].bar(x - width/2, accuracies, width, label='Accuracy', color='#3498db')
    axes[0].bar(x + width/2, roc_aucs, width, label='ROC-AUC', color='#e74c3c')
    axes[0].set_xlabel('Model')
    axes[0].set_ylabel('Score')
    axes[0].set_title('Model Performance Comparison', fontweight='bold')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(model_names, rotation=45, ha='right')
    axes[0].legend()
    axes[0].set_ylim([0.7, 1.0])
    
    # ROC curves
    for name, result in results.items():
        fpr, tpr, _ = roc_curve(y_test, result['y_pred_proba'])
        axes[1].plot(fpr, tpr, label=f"{name} (AUC={result['roc_auc']:.3f})", linewidth=2)
    
    axes[1].plot([0, 1], [0, 1], 'k--', label='Random', linewidth=1)
    axes[1].set_xlabel('False Positive Rate')
    axes[1].set_ylabel('True Positive Rate')
    axes[1].set_title('ROC Curves', fontweight='bold')
    axes[1].legend(loc='lower right')
    axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('outputs/07_model_comparison.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: 07_model_comparison.png")
    plt.close()

    # 2. Confusion matrix for best model
    best_model_name = max(results, key=lambda x: results[x]['roc_auc'])
    best_result = results[best_model_name]
    
    fig, ax = plt.subplots(figsize=(8, 6))
    cm = confusion_matrix(y_test, best_result['y_pred'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title(f'Confusion Matrix - {best_model_name}', fontweight='bold', pad=20)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_xticklabels(['Retained', 'Churned'])
    ax.set_yticklabels(['Retained', 'Churned'])
    plt.tight_layout()
    plt.savefig('outputs/08_confusion_matrix.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: 08_confusion_matrix.png")
    plt.close()
    
    # 3. Feature importance (for tree-based models)
    if best_model_name in ['Random Forest', 'Gradient Boosting', 'XGBoost']:
        fig, ax = plt.subplots(figsize=(10, 8))
        
        if best_model_name == 'XGBoost':
            importances = best_result['model'].feature_importances_
        else:
            importances = best_result['model'].feature_importances_
        
        indices = np.argsort(importances)[::-1][:10]
        
        ax.barh(range(len(indices)), importances[indices], color='#2ecc71')
        ax.set_yticks(range(len(indices)))
        ax.set_yticklabels([feature_names[i] for i in indices])
        ax.set_xlabel('Importance')
        ax.set_title(f'Top 10 Feature Importances - {best_model_name}', fontweight='bold')
        ax.invert_yaxis()
        
        plt.tight_layout()
        plt.savefig('outputs/09_feature_importance.png', dpi=300, bbox_inches='tight')
        print("✓ Saved: 09_feature_importance.png")
        plt.close()

def main():
    """Run complete model training pipeline"""
    print("\n" + "=" * 80)
    print("CHURN PREDICTION MODEL TRAINING")
    print("=" * 80)
    
    # Load and preprocess data
    X, y, df = load_and_preprocess_data()
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\nTraining set size: {len(X_train)}")
    print(f"Test set size: {len(X_test)}")
    
    # Train models
    results, scaler = train_models(X_train, X_test, y_train, y_test)
    
    # Evaluate best model
    best_model_name, best_result = evaluate_best_model(results, y_test, X_test, X.columns.tolist())
    
    # Create visualizations
    create_model_visualizations(results, y_test, X.columns.tolist())
    
    print("\n" + "=" * 80)
    print("✓ MODEL TRAINING COMPLETED SUCCESSFULLY!")
    print("=" * 80)
    print(f"\nBest Model: {best_model_name}")
    print(f"Models and artifacts saved to 'models/' directory")
    print("Visualizations saved to 'outputs/' directory")

if __name__ == "__main__":
    main()
