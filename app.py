from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd

# Load the trained model
model = joblib.load('service_recommendation_model.joblib')

# Initialize Flask app
app = Flask(__name__)
CORS(app)  # enable CORS so Salesforce LWC can call this API

@app.route('/', methods=['GET'])
def home():
    return "✅ Service Recommendation API is running. Use POST /predict to get recommendations."

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get JSON data from request
        data = request.get_json()

        # Convert to DataFrame
        df = pd.DataFrame([data])

        # Ensure correct column order
        features = df[['Industry', 'Location', 'NumberOfEmployees']]

        # Predict
        prediction = model.predict(features)
        predicted_service = prediction[0]

        # Return result as JSON
        return jsonify({'Service_Recommended': predicted_service})
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True)
