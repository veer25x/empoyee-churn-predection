"""
Employee Churn Prediction - Model Training Script
Trains model and saves to model/ directory
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import os

print("="*60)
print("🏢 EMPLOYEE CHURN PREDICTION - MODEL TRAINING")
print("="*60)

# Create model directory if it doesn't exist
os.makedirs('model', exist_ok=True)

# Generate synthetic employee data
np.random.seed(42)
n_samples = 2000

# Create features
data = {
    'age': np.random.randint(22, 60, n_samples),
    'years_at_company': np.random.randint(1, 20, n_samples),
    'salary': np.random.choice(['Low', 'Medium', 'High'], n_samples),
    'performance_rating': np.random.randint(1, 6, n_samples),
    'monthly_hours': np.random.randint(120, 250, n_samples),
    'projects_handled': np.random.randint(1, 10, n_samples),
    'promotion_last_year': np.random.choice([0, 1], n_samples),
    'department': np.random.choice(['IT', 'HR', 'Sales', 'Marketing', 'Finance'], n_samples),
    'distance_from_home': np.random.randint(1, 50, n_samples),
    'num_complaints': np.random.poisson(2, n_samples)
}

df = pd.DataFrame(data)

# Create churn target
churn_score = (
    (df['years_at_company'] < 2) * 0.3 +
    (df['salary'] == 'Low') * 0.3 +
    (df['performance_rating'] < 3) * 0.2 +
    (df['num_complaints'] > 3) * 0.2
)
df['churn'] = (churn_score > 0.4).astype(int)

print(f"📊 Dataset: {len(df)} employees")
print(f"   - Will churn: {df['churn'].sum()} ({df['churn'].mean()*100:.1f}%)")
print(f"   - Will stay: {len(df)-df['churn'].sum()} ({(1-df['churn'].mean())*100:.1f}%)")

# Encode categorical variables
label_encoders = {}
categorical_cols = ['salary', 'department']

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# Define features
feature_cols = ['age', 'years_at_company', 'salary', 'performance_rating', 
                'monthly_hours', 'projects_handled', 'promotion_last_year', 
                'department', 'distance_from_home', 'num_complaints']

X = df[feature_cols]
y = df['churn']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train model
model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
model.fit(X_train_scaled, y_train)

# Evaluate
accuracy = model.score(X_test_scaled, y_test)
print(f"\n✅ Model Accuracy: {accuracy:.2%}")

# Save model and preprocessing objects
joblib.dump(model, 'model/churn_model.pkl')
joblib.dump(scaler, 'model/scaler.pkl')
joblib.dump(feature_cols, 'model/columns.pkl')
joblib.dump(label_encoders, 'model/label_encoders.pkl')

print("\n💾 Model saved successfully:")
print("   - model/churn_model.pkl")
print("   - model/scaler.pkl")
print("   - model/columns.pkl")
print("   - model/label_encoders.pkl")

# Feature importance
print("\n🎯 Top 5 Important Features:")
importance_df = pd.DataFrame({
    'feature': feature_cols,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

for i, row in importance_df.head(5).iterrows():
    print(f"   - {row['feature']}: {row['importance']:.2%}")

print("\n✨ Training complete! Run 'python app.py' to start the web app.")