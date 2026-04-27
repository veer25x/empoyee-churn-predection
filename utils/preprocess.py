"""
Data Preprocessing Utilities for Employee Churn Prediction
"""

import pandas as pd
import joblib
import numpy as np

def load_model_artifacts():
    """Load saved model and preprocessing objects"""
    try:
        model = joblib.load('model/churn_model.pkl')
        scaler = joblib.load('model/scaler.pkl')
        columns = joblib.load('model/columns.pkl')
        label_encoders = joblib.load('model/label_encoders.pkl')
        return model, scaler, columns, label_encoders
    except Exception as e:
        print(f"Error loading model artifacts: {e}")
        return None, None, None, None

def preprocess_data(df, columns, label_encoders):
    """Preprocess input data for prediction"""
    # Check required columns
    missing_cols = set(columns) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing columns: {missing_cols}")
    
    # Select only required columns
    df_processed = df[columns].copy()
    
    # Encode categorical variables
    for col in ['salary', 'department']:
        if col in df_processed.columns and col in label_encoders:
            le = label_encoders[col]
            # Handle unknown categories
            df_processed[col] = df_processed[col].apply(
                lambda x: le.transform([x])[0] if x in le.classes_ else -1
            )
    
    return df_processed

def make_predictions(df, model, scaler):
    """Make churn predictions"""
    # Scale features
    X_scaled = scaler.transform(df)
    
    # Make predictions
    predictions = model.predict(X_scaled)
    probabilities = model.predict_proba(X_scaled)
    
    return predictions, probabilities

def add_predictions_to_df(df, predictions, probabilities):
    """Add prediction columns to dataframe"""
    df['churn_prediction'] = ['Will Leave' if p == 1 else 'Will Stay' for p in predictions]
    df['churn_confidence'] = [max(proba) * 100 for proba in probabilities]
    df['risk_level'] = df['churn_confidence'].apply(
        lambda x: 'High' if x > 80 else 'Medium' if x > 60 else 'Low'
    )
    return df

def get_churn_statistics(df, predictions):
    """Calculate churn statistics"""
    churn_count = sum(predictions)
    total = len(predictions)
    
    return {
        'total_employees': total,
        'will_leave': churn_count,
        'will_stay': total - churn_count,
        'churn_rate': round((churn_count / total) * 100, 2),
        'high_risk': len(df[df['risk_level'] == 'High']),
        'medium_risk': len(df[df['risk_level'] == 'Medium']),
        'low_risk': len(df[df['risk_level'] == 'Low'])
    }

def get_risky_employees(df, top_n=10):
    """Get top N high-risk employees"""
    high_risk_df = df[df['churn_prediction'] == 'Will Leave'].nlargest(top_n, 'churn_confidence')
    
    risky_employees = []
    for _, row in high_risk_df.iterrows():
        risky_employees.append({
            'age': row.get('age', 'N/A'),
            'years_at_company': row.get('years_at_company', 'N/A'),
            'salary': row.get('salary', 'N/A'),
            'performance_rating': row.get('performance_rating', 'N/A'),
            'churn_confidence': row['churn_confidence']
        })
    
    return risky_employees