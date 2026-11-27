from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load the pre-trained model
model = joblib.load('C:\\Users\\shrey\Downloads\\Heart_Disease_Prediction\Heart_Disease_Prediction\Models\\best_xgboost_heart_model.pkl')

@app.route('/', methods=['GET', 'POST'])
def predict():
    prediction = None
    risk_probability = None
    no_risk_probability = None

    if request.method == 'POST':
        try:
            # Retrieve form data
            features = [
                float(request.form['age']),
                float(request.form['resting_blood_pressure']),
                float(request.form['cholesterol']),
                float(request.form['fasting_blood_sugar']),
                float(request.form['max_heart_rate_achieved']),
                float(request.form['exercise_induced_angina']),
                float(request.form['st_depression']),
                float(request.form['sex_male']),
                float(request.form['chest_pain_type_atypical_angina']),
                float(request.form['chest_pain_type_non_anginal_pain']),
                float(request.form['chest_pain_type_typical_angina']),
                float(request.form['rest_ecg_left_ventricular_hypertrophheart']),
                float(request.form['rest_ecg_normal']),
                float(request.form['st_slope_flat']),
                float(request.form['st_slope_upsloping']),
            ]
            
            # Reshape and predict
            input_features = np.array(features).reshape(1, -1)
            prediction = int(model.predict(input_features)[0])  # Extract scalar prediction
            probabilities = model.predict_proba(input_features)[0]  # Extract probabilities array
            
            # Separate risk and no-risk probabilities
            risk_probability = round(float(probabilities[1])*100)
            no_risk_probability = round(float(probabilities[0])*100)
        except ValueError:
            prediction = "Invalid input. Please check the data format."

    return render_template(
        'index.html', 
        prediction=prediction, 
        risk_probability=risk_probability, 
        no_risk_probability=no_risk_probability
    )

if __name__ == '__main__':
    app.run(debug=True)
