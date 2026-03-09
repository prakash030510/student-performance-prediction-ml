from flask import Flask, render_template, request
import pickle
import numpy as np
import os

app = Flask(__name__)

# ---------------- LOAD MODEL (IMPORTANT PART) ----------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model_path = os.path.join(BASE_DIR, "model", "student_model.pkl")

model = pickle.load(open(model_path, "rb"))
# -------------------------------------------------------------

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    subject = request.form["subject"]
    reading = float(request.form["reading"])
    writing = float(request.form["writing"])

    # Model input (reading + writing → predict math)
    features = np.array([[reading, writing]])
    prediction = model.predict(features)[0]
    prediction = round(prediction, 2)

    # ---------- Recommendation Logic ----------
    if prediction >= 80:
        message = "Excellent performance! Keep doing advanced problems."
        hours = "1 hr/day"
    elif prediction >= 60:
        message = "Good performance. Revise concepts and practice daily."
        hours = "2 hrs/day"
    elif prediction >= 40:
        message = "Average performance. Practice problems regularly."
        hours = "3 hrs/day"
    else:
        message = "Needs improvement. Focus on basics and revise."
        hours = "4 hrs/day"

    # subject based advice
    if subject == "Maths":
        subject_tip = "Practice formulas and problem solving."
    elif subject == "Reading":
        subject_tip = "Read passages daily and improve vocabulary."
    else:
        subject_tip = "Practice writing essays and grammar."

    return render_template(
        "result.html",
        prediction=prediction,
        message=message,
        hours=hours,
        subject=subject,
        subject_tip=subject_tip
    )


if __name__ == "__main__":
    app.run(debug=True)