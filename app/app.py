from flask import Flask, jsonify, request, render_template
from flask_cors import CORS
import pandas as pd
import joblib
from pathlib import Path
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

# Required features for the model
REQUIRED_FEATURES = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges"
]

_model_cache = None

def load_model():
    """Load model with caching to avoid reloading on every request"""
    global _model_cache
    
    if _model_cache is not None:
        return _model_cache
    
    try:
        model_path = Path(__file__).resolve().parent.parent / 'model/log_reg_pipeline.joblib'
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found at {model_path}")
        
        _model_cache = joblib.load(model_path)
        logger.info("Model loaded successfully")
        return _model_cache
    except Exception as e:
        logger.error(f"Error loading model: {str(e)}")
        raise


def validate_input(data):
    """Validate input data"""
    if not isinstance(data, dict):
        return False, "Input must be a JSON object"
    
    missing_fields = [field for field in REQUIRED_FEATURES if field not in data]
    if missing_fields:
        return False, f"Missing required fields: {', '.join(missing_fields)}"
    
    # Validate numeric fields
    numeric_fields = ['tenure', 'MonthlyCharges', 'TotalCharges', 'SeniorCitizen']
    for field in numeric_fields:
        try:
            float(data.get(field))
        except (TypeError, ValueError):
            return False, f"Field '{field}' must be numeric"
    
    return True, "Valid"


def extract_data(data):
    """Extract and prepare data for prediction"""
    df = pd.DataFrame({
        "gender": [data.get('gender')],
        "SeniorCitizen": [data.get('SeniorCitizen')],
        "Partner": [data.get('Partner')],
        "Dependents": [data.get('Dependents')],
        "tenure": [data.get('tenure')],
        "PhoneService": [data.get('PhoneService')],
        "MultipleLines": [data.get('MultipleLines')],
        "InternetService": [data.get('InternetService')],
        "OnlineSecurity": [data.get('OnlineSecurity')],
        "OnlineBackup": [data.get('OnlineBackup')],
        "DeviceProtection": [data.get('DeviceProtection')],
        "TechSupport": [data.get('TechSupport')],
        "StreamingTV": [data.get('StreamingTV')],
        "StreamingMovies": [data.get('StreamingMovies')],
        "Contract": [data.get('Contract')],
        "PaperlessBilling": [data.get('PaperlessBilling')],
        "PaymentMethod": [data.get('PaymentMethod')],
        "MonthlyCharges": [data.get('MonthlyCharges')],
        "TotalCharges": [data.get('TotalCharges')]
    })
    return df


@app.post('/predict')
def predict():
    """Make prediction endpoint with error handling"""
    try:
        data = request.get_json()
        
        if data is None:
            logger.warning("No JSON data provided in request")
            return jsonify({'error': 'No JSON data provided'}), 400
        
        # Validate input
        is_valid, message = validate_input(data)
        if not is_valid:
            logger.warning(f"Invalid input: {message}")
            return jsonify({'error': message}), 400
        
        # Extract and predict
        df = extract_data(data)
        model = load_model()
        pred = model.predict(df)
        
        logger.info(f"Prediction made successfully: {pred[0]}")
        return jsonify({
            'churn_prediction': str(pred[0]),
            'status': 'success'
        }), 200
        
    except Exception as e:
        logger.error(f"Error in prediction: {str(e)}")
        return jsonify({'error': 'Internal server error', 'details': str(e)}), 500


@app.get('/')
def index():
    """Serve the main page"""
    try:
        return render_template('index.html')
    except Exception as e:
        logger.error(f"Error serving index page: {str(e)}")
        return jsonify({'error': 'Error loading page'}), 500


@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return jsonify({'error': 'Endpoint not found'}), 404


@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors"""
    logger.error(f"Internal server error: {str(error)}")
    return jsonify({'error': 'Internal server error'}), 500


if __name__ == '__main__':
    logger.info("Starting Flask application")
    app.run(host='0.0.0.0', port=5000, debug=False)