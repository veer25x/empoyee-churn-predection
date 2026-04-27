#!/bin/bash
echo "========================================="
echo "Building Employee Churn Predictor"
echo "========================================="

# Install dependencies
echo "📦 Installing Python packages..."
pip install --upgrade pip
pip install -r requirements.txt

# Train the model
echo "🤖 Training ML model..."
python train.py

# Create necessary directories
mkdir -p uploads static

echo "✅ Build complete!"