#!/bin/bash

echo "==============================================="
echo "   🏏 IPL 2026 Prediction Pipeline Auto-Run"
echo "==============================================="

# Navigate to the correct directory just in case it's run from elsewhere
cd "/Users/kamaleshs/Documents/Ipl ML model"

echo "0️⃣  Auto-fetching Latest Match Results from Wikipedia..."
python src/data_collection/fetch_results.py
if [ $? -ne 0 ]; then
    echo "⚠️  Results fetch failed — continuing with existing data."
fi

echo -e "\n1️⃣  Fetching Live Points Table from Wikipedia..."
python src/data_collection/auto_points_scraper.py
if [ $? -ne 0 ]; then
    echo "❌ Points scraper failed! Stopping pipeline."
    exit 1
fi

echo -e "\n2️⃣  Retraining Machine Learning Model..."
python src/models/train_model.py
if [ $? -ne 0 ]; then
    echo "❌ Model training failed! Stopping pipeline."
    exit 1
fi

echo -e "\n3️⃣  Generating Predictions with Actual Results..."
python src/models/predict_winners.py
if [ $? -ne 0 ]; then
    echo "❌ Prediction script failed!"
    exit 1
fi

echo -e "\n✅ Pipeline finished successfully!"
