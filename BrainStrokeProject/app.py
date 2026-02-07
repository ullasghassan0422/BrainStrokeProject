# app.py (Simplified - PDF Generator REMOVED)

from flask import Flask, request, render_template, url_for
import joblib
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import os

app = Flask(__name__)

# --- CONFIGURATION & MODEL LOADING ---
UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
MODELS_FOLDER = 'models'
try:
    rf_model_path = os.path.join(MODELS_FOLDER, 'stroke_rf_model.pkl')
    cnn_model_path = os.path.join(MODELS_FOLDER, 'brain_stroke_detection_cnn.h5')
    rf_model = joblib.load(rf_model_path)
    cnn_model = load_model(cnn_model_path)
    print("✅ Models loaded successfully!")
except Exception as e:
    print(f"❌ Error loading models: {e}")
    exit()

if not os.path.exists(app.config['UPLOAD_FOLDER']):
    os.makedirs(app.config['UPLOAD_FOLDER'])

def generate_recommendations(age, hypertension, heart_disease, bmi, avg_glucose_level, smoking_status):
    recommendations = []
    if bmi >= 30: recommendations.append("High Priority: Your BMI is in the obese range, a significant risk factor. A structured diet and exercise plan is highly recommended. Consult a doctor or nutritionist.")
    elif bmi >= 25: recommendations.append("Medium Priority: Your BMI is in the overweight range. Increasing physical activity and making mindful dietary choices can help reduce it to a healthier level.")
    if hypertension == 1: recommendations.append("High Priority: You have indicated hypertension. It's crucial to monitor your blood pressure regularly and follow your doctor's advice on medication and lifestyle changes, such as a low-sodium diet.")
    if heart_disease == 1: recommendations.append("High Priority: With a history of heart disease, it is vital to manage all other risk factors. Adhere to prescribed treatments and maintain a heart-healthy lifestyle.")
    if avg_glucose_level > 140: recommendations.append("Medium Priority: Your average glucose level is elevated. Reducing sugar and refined carbohydrate intake, along with regular exercise, can help manage blood sugar. Discuss this with a doctor.")
    if smoking_status == "smokes": recommendations.append("High Priority: Smoking is one of the most significant risk factors for stroke. Seeking resources to quit smoking is the single most effective step you can take for your cardiovascular health.")
    if age > 60 and not recommendations: recommendations.append("General Advice: As age is a non-modifiable risk factor, regular health check-ups are important to monitor blood pressure, cholesterol, and blood sugar levels proactively.")
    if not recommendations: recommendations.append("Good Standing: Your key modifiable risk factors appear to be well-managed. Continue to maintain a healthy lifestyle, balanced diet, and regular exercise.")
    return recommendations

# --- ROUTES ---
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get form data and generate recommendations
        age = float(request.form['age'])
        hypertension = int(request.form['hypertension'])
        heart_disease = int(request.form['heart_disease'])
        bmi = float(request.form['bmi'])
        avg_glucose_level = float(request.form['avg_glucose_level'])
        smoking_status = request.form['smoking_status']
        recommendations = generate_recommendations(age, hypertension, heart_disease, bmi, avg_glucose_level, smoking_status)
        
        # Prepare data for model prediction
        input_dict = { 'id': [0], 'age': [age], 'hypertension': [hypertension], 'heart_disease': [heart_disease], 'avg_glucose_level': [avg_glucose_level], 'bmi': [bmi], 'gender_Male': [1 if request.form['gender'] == 'Male' else 0], 'gender_Other': [1 if request.form['gender'] == 'Other' else 0], 'ever_married_Yes': [1 if request.form['ever_married'] == 'Yes' else 0], 'work_type_Never_worked': [1 if request.form['work_type'] == 'Never_worked' else 0], 'work_type_Private': [1 if request.form['work_type'] == 'Private' else 0], 'work_type_Self-employed': [1 if request.form['work_type'] == 'Self-employed' else 0], 'work_type_children': [1 if request.form['work_type'] == 'children' else 0], 'Residence_type_Urban': [1 if request.form['residence_type'] == 'Urban' else 0], 'smoking_status_formerly smoked': [1 if request.form['smoking_status'] == 'formerly smoked' else 0], 'smoking_status_never smoked': [1 if request.form['smoking_status'] == 'never smoked' else 0], 'smoking_status_smokes': [1 if request.form['smoking_status'] == 'smokes' else 0] }
        df = pd.DataFrame(input_dict)
        for col in rf_model.feature_names_in_:
            if col not in df.columns: df[col] = 0
        df = df[rf_model.feature_names_in_]
        
        # Get prediction and probability
        probabilities = rf_model.predict_proba(df)[0]
        no_risk_prob, high_risk_prob = probabilities[0], probabilities[1]
        
        if high_risk_prob > 0.5:
            result = "⚠️ High Stroke Risk"
            probability_percent = high_risk_prob * 100
        else:
            result = "✅ No Stroke Risk"
            probability_percent = no_risk_prob * 100
            
        probability_str = f"{probability_percent:.2f}%"

        return render_template('index.html', result=result, probability=probability_str, recommendations=recommendations)

    except Exception as e:
        return f"❌ Error during prediction: {str(e)}"

@app.route('/detection', methods=['GET', 'POST'])
def detection():
    result = None
    confidence_str = None
    image_url = None
    diagnosis_info = None

    if request.method == 'POST':
        if 'file' not in request.files: return "No file part"
        file = request.files['file']
        if file.filename == '': return "No selected file"
        
        if file:
            filename = file.filename
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            image_url = url_for('static', filename='uploads/' + filename)
            
            img = image.load_img(filepath, target_size=(150, 150))
            img_array = image.img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0) / 255.0
            
            prediction_score = cnn_model.predict(img_array)[0][0]
            
            if prediction_score > 0.5:
                result = "🧠 Hemorrhagic Stroke Detected"
                confidence = prediction_score * 100
                diagnosis_info = {
                    "title": "Recommended Next Steps & Diagnosis",
                    "steps": [
                        "Immediate Action: This finding requires urgent medical evaluation.",
                        "What this means: The model indicates a high probability of a hemorrhagic stroke.",
                        "Clinical Next Steps: A doctor will likely confirm this with a CT scan and neurological exam.",
                        "Potential Treatments: Treatment focuses on controlling bleeding and reducing pressure on the brain."
                    ],
                    "disclaimer": "Disclaimer: This is an AI-powered tool and not a substitute for professional medical advice."
                }
            else:
                result = "✅ No Stroke Detected (Normal)"
                confidence = (1 - prediction_score) * 100
            
            confidence_str = f"{confidence:.2f}%"
    
    return render_template('upload.html', 
                           result=result, 
                           confidence=confidence_str, 
                           image_url=image_url,
                           diagnosis_info=diagnosis_info)

if __name__ == "__main__":
    app.run(debug=True)