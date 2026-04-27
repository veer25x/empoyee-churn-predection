"""
Employee Churn Prediction - Flask Web Application
Updated with better error handling and sample data generator
"""

from flask import Flask, render_template, request, redirect, flash, send_file, make_response
import pandas as pd
import io
import os
from werkzeug.utils import secure_filename
import sys

# Add utils to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'utils'))

from preprocess import (
    load_model_artifacts, preprocess_data, make_predictions,
    add_predictions_to_df, get_churn_statistics, get_risky_employees
)

app = Flask(__name__)
app.secret_key = 'employee-churn-prediction-secret-key'
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB

# Create necessary directories
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('static', exist_ok=True)

# Define required columns
REQUIRED_COLUMNS = [
    'age', 'years_at_company', 'salary', 'performance_rating', 
    'monthly_hours', 'projects_handled', 'promotion_last_year', 
    'department', 'distance_from_home', 'num_complaints'
]

# Load model artifacts
print("\n🔄 Loading model artifacts...")
model, scaler, columns, label_encoders = load_model_artifacts()

if model is None:
    print("⚠️ Model not found! Please run 'python train.py' first.")
else:
    print("✅ Model loaded successfully!")

@app.route('/')
def home():
    return render_template('index.html', required_columns=REQUIRED_COLUMNS)

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        flash('⚠️ Model not loaded! Please train the model first.', 'error')
        return redirect('/')
    
    # Check if file was uploaded
    if 'file' not in request.files:
        flash('❌ No file uploaded!', 'error')
        return redirect('/')
    
    file = request.files['file']
    
    if file.filename == '':
        flash('❌ No file selected!', 'error')
        return redirect('/')
    
    if not file.filename.endswith(('.csv', '.xlsx')):
        flash('❌ Please upload CSV or Excel file!', 'error')
        return redirect('/')
    
    try:
        # Save and read file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Read based on file type
        if filename.endswith('.csv'):
            df = pd.read_csv(filepath)
        else:
            df = pd.read_excel(filepath)
        
        # Check if dataframe is empty
        if df.empty:
            flash('❌ The uploaded file is empty!', 'error')
            return redirect('/')
        
        # Check for required columns
        missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]
        
        if missing_columns:
            error_msg = f"Missing columns: {', '.join(missing_columns)}"
            flash(f'❌ {error_msg}', 'error')
            
            # Show what columns were found
            found_columns = list(df.columns)
            flash(f'📋 Found columns: {", ".join(found_columns[:10])}', 'info')
            
            return render_template('index.html', 
                                 error_details=True,
                                 missing_columns=missing_columns,
                                 found_columns=found_columns,
                                 required_columns=REQUIRED_COLUMNS)
        
        # Preprocess data
        df_processed = preprocess_data(df, columns, label_encoders)
        
        # Make predictions
        predictions, probabilities = make_predictions(df_processed, model, scaler)
        
        # Add predictions to dataframe
        df = add_predictions_to_df(df, predictions, probabilities)
        
        # Get statistics
        stats = get_churn_statistics(df, predictions)
        
        # Get risky employees
        risky_employees = get_risky_employees(df, top_n=10)
        
        # Save results
        result_filename = f"churn_results_{filename}"
        result_path = os.path.join(app.config['UPLOAD_FOLDER'], result_filename)
        df.to_csv(result_path, index=False)
        
        # Prepare preview data (first 20 rows)
        preview_data = df.head(20).to_dict('records')
        
        flash(f'✅ Predictions complete! {stats["will_leave"]} employees predicted to leave.', 'success')
        
        return render_template('index.html', 
                             stats=stats,
                             risky_employees=risky_employees,
                             preview_data=preview_data,
                             result_filename=result_filename,
                             required_columns=REQUIRED_COLUMNS)
    
    except Exception as e:
        flash(f'❌ Error processing file: {str(e)}', 'error')
        return redirect('/')
    
    finally:
        # Clean up uploaded file
        if os.path.exists(filepath):
            os.remove(filepath)

@app.route('/download/<filename>')
def download_file(filename):
    """Download prediction results"""
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    if os.path.exists(filepath):
        return send_file(filepath, as_attachment=True, download_name=filename)
    else:
        flash('❌ File not found!', 'error')
        return redirect('/')

@app.route('/sample-data')
def download_sample_data():
    """Download properly formatted sample employee data"""
    
    # Create properly formatted sample data with ALL required columns
    sample_data = pd.DataFrame({
        'age': [35, 28, 42, 31, 45, 29, 38, 33, 41, 36],
        'years_at_company': [5, 1, 10, 3, 8, 2, 6, 4, 12, 7],
        'salary': ['High', 'Low', 'Medium', 'Medium', 'High', 'Low', 'Medium', 'High', 'Medium', 'Low'],
        'performance_rating': [4, 3, 5, 2, 4, 3, 4, 5, 3, 4],
        'monthly_hours': [160, 200, 150, 180, 140, 210, 170, 155, 145, 175],
        'projects_handled': [6, 2, 8, 4, 7, 3, 5, 6, 9, 5],
        'promotion_last_year': [1, 0, 1, 0, 1, 0, 1, 0, 1, 0],
        'department': ['IT', 'Sales', 'Finance', 'Marketing', 'HR', 'IT', 'Sales', 'Finance', 'Marketing', 'HR'],
        'distance_from_home': [15, 25, 10, 30, 20, 18, 22, 12, 28, 16],
        'num_complaints': [1, 4, 0, 2, 1, 3, 1, 0, 2, 1]
    })
    
    # Save to bytes buffer
    output = io.BytesIO()
    sample_data.to_csv(output, index=False)
    output.seek(0)
    
    return send_file(
        output, 
        as_attachment=True, 
        download_name='sample_employees.csv',
        mimetype='text/csv'
    )

@app.route('/check-format')
def check_format():
    """Check if model files exist and are valid"""
    model_files_exist = all([
        os.path.exists('model/churn_model.pkl'),
        os.path.exists('model/scaler.pkl'),
        os.path.exists('model/columns.pkl')
    ])
    
    return {
        'model_loaded': model is not None,
        'model_files_exist': model_files_exist,
        'required_columns': REQUIRED_COLUMNS
    }

if __name__ == '__main__':
    app.run(debug=True, port=5000)
    # Add this at the end of your app.py
if __name__ == '__main__':
    import os
    # Get port from environment variable (for cloud platforms)
    port = int(os.environ.get('PORT', 5000))
    # Bind to all interfaces (required for cloud deployment)
    app.run(host='0.0.0.0', port=port, debug=False)