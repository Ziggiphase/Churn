from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd
import numpy as np
import os

# Initialize the Flask application
app = Flask(__name__)

# Define paths to your saved artifacts
# Make sure these files are in the same directory as app.py (or in a 'models/' folder)
MODEL_PATH = 'model.pkl'
OHE_PATH = 'ohe.pkl'
SCALER_PATH = 'scaler.pkl'
LE_PATH = 'le.pkl'

# Load the saved model and preprocessors at startup
try:
    model = joblib.load(MODEL_PATH)
    ohe = joblib.load(OHE_PATH)
    scaler = joblib.load(SCALER_PATH)
    le = joblib.load(LE_PATH)
    print("Successfully loaded model and preprocessors.")
except Exception as e:
    print(f"Error loading artifacts: {e}")
    model = ohe = scaler = le = None

# Exact column lists matching your training notebook
CAT_COLS = [
    'gender', 'Partner', 'Dependents', 'PhoneService', 'MultipleLines',
    'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
    'TechSupport', 'StreamingTV', 'StreamingMovies', 'Contract',
    'PaperlessBilling', 'PaymentMethod'
]

# Note: Adjust 'TotalCharges' here if you converted it to numeric during training
NUM_COLS = ['tenure', 'MonthlyCharges', 'TotalCharges']

@app.route('/', methods=['GET'])
def home():
    """
    Serves the main frontend HTML page.
    """
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """
    Receives JSON data from the frontend, applies the exact same preprocessing
    used during training, and returns the churn prediction and probability.
    """
    if not all([model, ohe, scaler, le]):
        return jsonify({'error': 'Model or preprocessors not loaded properly.'}), 500

    try:
        # 1. Get the JSON data sent from the frontend
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No input data provided.'}), 400

        # 2. Convert input data into a single-row Pandas DataFrame
        df = pd.DataFrame([data])

        # 3. Ensure numeric columns are strictly numeric (handles TotalCharges edge cases)
        for col in NUM_COLS:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0.0)

        # 4. Apply OneHotEncoder (matching your notebook's exact steps)
        # ohe.set_output(transform="pandas") was used in training, so it returns a DataFrame
        enc_data = ohe.transform(df[CAT_COLS])
        df = pd.concat([df.drop(columns=CAT_COLS), enc_data], axis=1)

        # 5. Apply StandardScaler to numerical columns
        df[NUM_COLS] = scaler.transform(df[NUM_COLS])

        # 6. Align columns with the exact order the model expects
        if hasattr(model, 'feature_names_in_'):
            df = df[model.feature_names_in_]

        # 7. Make prediction and get probability
        prediction_encoded = model.predict(df)
        prediction_label = le.inverse_transform(prediction_encoded)[0]
        
        # Get probability of Churn (assuming index 1 is 'Yes' / Churn)
        probabilities = model.predict_proba(df)[0]
        churn_probability = float(probabilities[1]) * 100

        # 8. Return the result as JSON
        return jsonify({
            'prediction': prediction_label,
            'churn_probability': round(churn_probability, 2)
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # Use the PORT environment variable provided by Render, defaulting to 5000 locally
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)