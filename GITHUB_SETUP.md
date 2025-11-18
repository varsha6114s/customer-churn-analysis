# GitHub Setup Instructions

## Push to GitHub

Follow these steps to push this project to GitHub:

### 1. Create a new repository on GitHub
- Go to https://github.com/new
- Repository name: `customer-churn-analysis`
- Description: `Customer Retention & Churn Analysis with ML and Interactive Dashboard`
- Choose Public or Private
- **DO NOT** initialize with README, .gitignore, or license (we already have these)
- Click "Create repository"

### 2. Push your code
Run these commands in your terminal:

```bash
# Add your GitHub repository as remote
git remote add origin https://github.com/YOUR_USERNAME/customer-churn-analysis.git

# Push to GitHub
git branch -M main
git push -u origin main
```

Replace `YOUR_USERNAME` with your actual GitHub username.

### 3. Verify
Visit your repository on GitHub to see all files uploaded!

## Alternative: Using GitHub CLI

If you have GitHub CLI installed:

```bash
gh repo create customer-churn-analysis --public --source=. --remote=origin --push
```

## What's Included

✅ Complete source code (data generation, EDA, ML models, segmentation)
✅ 13 visualization outputs
✅ Trained ML models
✅ Interactive Streamlit dashboard
✅ Comprehensive documentation
✅ Requirements.txt for easy setup
✅ .gitignore configured
