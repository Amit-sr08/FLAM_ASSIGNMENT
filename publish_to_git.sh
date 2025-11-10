#!/bin/sh
set -e

# Initialize and prepare to publish this variant as a new repository
git init
git add .
git commit -m "Initial commit: AI_Project_Variant (parametric curve fitting)"

echo ""
echo "Next steps to publish:"
echo "  1) Create a new empty repo named 'AI_Project_Variant' (e.g., on GitHub)."
echo "  2) Add it as a remote, for example:"
echo "       git remote add origin <YOUR_NEW_REPO_URL>"
echo "  3) Push the current branch:"
echo "       git branch -M main"
echo "       git push -u origin main"
echo ""
echo "✓ Local repository initialized and initial commit created."


