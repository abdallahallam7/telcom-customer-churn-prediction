# Telco Customer Churn Prediction

A machine learning project to predict customer churn for a telecom company using a Flask web application.

## Project Overview

This project implements a **Logistic Regression pipeline** to predict whether a customer will churn (leave the service). The model is exposed through a REST API built with Flask and can be deployed using Docker.

## Project Structure

```
.
├── app/
│   ├── app.py              # Flask application with prediction endpoints
│   └── templates/
│       └── index.html      # Web interface for predictions
├── data/
│   └── Telco-Customer-Churn.csv  # Training dataset
├── model/
│   └── log_reg_pipeline.joblib   # Trained model
├── notebooks/
│   ├── telcom_customer_churn_prediction.ipynb  # Model training notebook
│   └── Model_Inference.ipynb                   # Inference examples
├── Dockerfile              # Docker configuration
├── requirements.txt        # Python dependencies
└── README.md              # This file
```

## Features

- **Machine Learning Model**: Logistic Regression pipeline trained on telecom customer data
- **REST API**: Flask endpoints for predictions
- **Web Interface**: User-friendly HTML form for making predictions
- **Docker Support**: Easy deployment using Docker containers
- **Error Handling**: Comprehensive input validation and error responses
- **Logging**: Application logging for debugging and monitoring
- **CORS Support**: Cross-origin request handling

## Installation

### Local Setup

1. Clone the repository:
```bash
git clone https://github.com/yourusername/telcom-customer-churn-prediction.git
cd telcom-customer-churn-prediction
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Run the application:
```bash
python app/app.py
```

The application will be available at `http://localhost:5000`

### Docker Setup

1. Build the Docker image:
```bash
docker build -t telco-churn-prediction .
```

2. Run the container:
```bash
docker run -p 5000:5000 telco-churn-prediction
```

## Usage

### Web Interface

1. Open your browser and navigate to `http://localhost:5000`
2. Fill in the customer information
3. Click "Predict" to see the churn prediction

### API Endpoint

**POST** `/predict`

Request body (JSON):
```json
{
  "gender": "Male",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "No",
  "tenure": 24,
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "Fiber optic",
  "OnlineSecurity": "No",
  "OnlineBackup": "No",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "No",
  "StreamingMovies": "No",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 65.0,
  "TotalCharges": 1560.0
}
```

Response:
```json
{
  "churn_prediction": "No",
  "status": "success"
}
```

## Model Features

The model uses the following customer attributes for prediction:

- **Demographics**: gender, SeniorCitizen, Partner, Dependents
- **Services**: PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies
- **Account**: tenure, Contract, PaperlessBilling, PaymentMethod
- **Financial**: MonthlyCharges, TotalCharges

## Development

### Training the Model

To retrain the model, run the Jupyter notebook:
```bash
jupyter notebook notebooks/telcom_customer_churn_prediction.ipynb
```

### Testing the Model

For inference examples and testing, see:
```bash
jupyter notebook notebooks/Model_Inference.ipynb
```

## Requirements

- Python 3.11+
- Flask 3.0.0
- scikit-learn 1.6.1
- pandas, numpy, joblib
- Docker (for containerized deployment)

See `requirements.txt` for the complete list of dependencies.

## Error Handling

The API includes comprehensive error handling:

- **400 Bad Request**: Invalid input data or missing required fields
- **404 Not Found**: Endpoint not found
- **500 Internal Server Error**: Server-side errors

All errors include descriptive messages to help with debugging.

## Logging

The application logs important events and errors:
- Model loading
- Predictions made
- Validation errors
- Server errors

Logs are printed to the console and can be redirected to a file if needed.

## Performance Optimization

- **Model Caching**: The model is cached after first load to avoid reloading on every request
- **Input Validation**: Validates data before model prediction to prevent unnecessary computation
- **Gunicorn**: Production server uses Gunicorn with 2 workers

## Contributing

Contributions are welcome! Please feel free to open issues or submit pull requests.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Contact

For questions or suggestions, please open an issue in the repository.

---

**Last Updated**: June 2026
