#!/bin/bash

# Script to push Customer Churn Analysis project to GitHub
# Make sure you've created a repository on GitHub first!

echo "=================================================="
echo "Push Customer Churn Analysis to GitHub"
echo "=================================================="
echo ""

# Check if repository name is provided
if [ -z "$1" ]; then
    echo "Usage: ./PUSH_TO_GITHUB.sh <github-username>"
    echo "Example: ./PUSH_TO_GITHUB.sh johndoe"
    echo ""
    echo "Or manually run these commands:"
    echo "  git remote add origin https://github.com/YOUR_USERNAME/customer-churn-analysis.git"
    echo "  git branch -M main"
    echo "  git push -u origin main"
    exit 1
fi

USERNAME=$1
REPO_URL="https://github.com/$USERNAME/customer-churn-analysis.git"

echo "GitHub Username: $USERNAME"
echo "Repository URL: $REPO_URL"
echo ""

# Check if remote already exists
if git remote | grep -q "origin"; then
    echo "⚠️  Remote 'origin' already exists. Removing it..."
    git remote remove origin
fi

# Add remote
echo "Adding remote repository..."
git remote add origin $REPO_URL

# Push to GitHub
echo "Pushing to GitHub..."
git branch -M main
git push -u origin main

echo ""
echo "=================================================="
echo "✅ Successfully pushed to GitHub!"
echo "=================================================="
echo ""
echo "View your repository at:"
echo "https://github.com/$USERNAME/customer-churn-analysis"
echo ""
