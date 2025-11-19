from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np

# Load the model and scaler
model = joblib.load(open('diabetes_rf_model.pkl', 'rb'))
scaler = joblib.load(open('scaler.pkl', 'rb'))

from flask_cors import CORS

app = Flask(__name__)
CORS(app, resources={r"/predict": {"origins": "https://ejie.great-site.net"}})

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()

    # Extract raw input data
    gender = data['gender']
    age = data['age']
    hypertension = data['hypertension']
    heart_disease = data['heart_disease']
    smoking_history = data['smoking_history']
    bmi = data['bmi']
    hba1c_level = data['hba1c_level']
    blood_glucose_level = data['blood_glucose_level']

    # Encode gender: Male = 1, Female = 0
    gender_encoded = 1 if gender.lower() == 'male' else 0

    # Encode smoking history
    smoking_map = {
        'never': 0,
        'former': 1,
        'current': 2,
        'not current': 3,
        'ever': 4,
        'no info': 5
    }
    smoking_encoded = smoking_map.get(smoking_history.lower(), -1)
    
    if smoking_encoded == -1:
        return jsonify({'error': 'Invalid smoking history value'}), 400

    # Form the input data in the correct order
    input_features = [[
        gender_encoded,
        age,
        hypertension,
        heart_disease,
        smoking_encoded,
        bmi,
        hba1c_level,
        blood_glucose_level
    ]]

    # Scale input
    scaled_input = scaler.transform(input_features)

    # Predict
    prediction = model.predict(scaled_input)[0]

    return jsonify({'prediction': int(prediction)})

# if __name__ == '__main__':
#     app.run(debug=True)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)

