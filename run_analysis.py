"""
Main script to run the complete churn analysis pipeline
"""
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

def main():
    """Run complete analysis pipeline"""
    print("\n" + "=" * 80)
    print("CUSTOMER RETENTION & CHURN ANALYSIS - COMPLETE PIPELINE")
    print("=" * 80)
    
    # Step 1: Generate data
    print("\n[1/4] Generating synthetic customer data...")
    from data_generator import main as generate_data
    generate_data()
    
    # Step 2: Exploratory Data Analysis
    print("\n[2/4] Running exploratory data analysis...")
    from eda import main as run_eda
    run_eda()
    
    # Step 3: Train churn prediction models
    print("\n[3/4] Training churn prediction models...")
    from churn_model import main as train_model
    train_model()
    
    # Step 4: Customer segmentation
    print("\n[4/4] Performing customer segmentation...")
    from segmentation import main as run_segmentation
    run_segmentation()
    
    print("\n" + "=" * 80)
    print("✓ ANALYSIS PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 80)
    print("\nNext steps:")
    print("1. Review visualizations in 'outputs/' directory")
    print("2. Check models in 'models/' directory")
    print("3. Launch dashboard: streamlit run src/dashboard.py")
    print("=" * 80 + "\n")

if __name__ == "__main__":
    main()
