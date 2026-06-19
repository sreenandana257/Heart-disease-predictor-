from flask import Flask, render_template, request
import numpy as np
import joblib
from tensorflow.keras.models import load_model
import os

print(os.getcwd())
app = Flask(__name__)

# Load saved files
model = load_model("heart_ann_model.h5")
scaler = joblib.load("heart_scaler.pkl")
thal_encoder = joblib.load("thal_encoder.pkl")


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():

    age = float(request.form['age'])
    sex = int(request.form['sex'])
    cp = int(request.form['cp'])
    trestbps = float(request.form['trestbps'])
    chol = float(request.form['chol'])
    fbs = int(request.form['fbs'])
    restecg = int(request.form['restecg'])
    thalach = float(request.form['thalach'])
    exang = int(request.form['exang'])
    oldpeak = float(request.form['oldpeak'])
    slope = int(request.form['slope'])
    ca = int(request.form['ca'])
    thal = request.form['thal']

    # Encode thal
    thal = thal_encoder.transform([thal])[0]

    patient = np.array([[age, sex, cp, trestbps, chol,
                         fbs, restecg, thalach,
                         exang, oldpeak, slope, ca, thal]])

    patient = scaler.transform(patient)

    probability = model.predict(patient)[0][0]

    result = "Heart Disease Detected" if probability > 0.5 else "No Heart Disease"

    return render_template(
        "index.html",
        prediction=result,
        probability=round(probability*100, 2)
    )


if __name__ == "__main__":
    app.run(debug=True)