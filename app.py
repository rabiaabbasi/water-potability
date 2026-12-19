import os
import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request
from tensorflow import keras

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")

app = Flask(__name__)

# Load the trained ANN and the preprocessing objects saved in Lab Task 4
model = keras.models.load_model(os.path.join(MODEL_DIR, "water_ann_model.keras"))
imputer = joblib.load(os.path.join(MODEL_DIR, "imputer.pkl"))
scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))

# Feature ORDER must be identical to the training data columns
FEATURES = [
    {"name": "ph",              "label": "pH",                          "hint": "0 - 14, e.g. 7.0"},
    {"name": "Hardness",        "label": "Hardness (mg/L)",             "hint": "e.g. 196"},
    {"name": "Solids",          "label": "Solids / TDS (ppm)",          "hint": "e.g. 20000"},
    {"name": "Chloramines",     "label": "Chloramines (ppm)",           "hint": "e.g. 7"},
    {"name": "Sulfate",         "label": "Sulfate (mg/L)",              "hint": "e.g. 333"},
    {"name": "Conductivity",    "label": "Conductivity (μS/cm)",        "hint": "e.g. 420"},
    {"name": "Organic_carbon",  "label": "Organic Carbon (ppm)",        "hint": "e.g. 14"},
    {"name": "Trihalomethanes", "label": "Trihalomethanes (μg/L)",      "hint": "e.g. 66"},
    {"name": "Turbidity",       "label": "Turbidity (NTU)",             "hint": "e.g. 4"},
]
FEATURE_NAMES = [f["name"] for f in FEATURES]


def validate(form):
    """Return (values, errors). Checks for empty, non-numeric and impossible values."""
    values, errors = [], []
    for f in FEATURES:
        raw = (form.get(f["name"]) or "").strip()
        if raw == "":
            errors.append(f"{f['label']} is required.")
            continue
        try:
            val = float(raw)
        except ValueError:
            errors.append(f"{f['label']} must be a number.")
            continue
        if not np.isfinite(val) or val < 0:
            errors.append(f"{f['label']} must be zero or a positive number.")
            continue
        if f["name"] == "ph" and val > 14:
            errors.append("pH must be between 0 and 14.")
            continue
        values.append(val)
    return values, errors


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "GET":
        return render_template("predict.html", features=FEATURES, form={}, errors=[])

    values, errors = validate(request.form)
    if errors:
        return render_template("predict.html", features=FEATURES,
                               form=request.form, errors=errors)

    # Same preprocessing as training: impute -> scale -> ANN
    X = pd.DataFrame([values], columns=FEATURE_NAMES)
    X = imputer.transform(X)
    X = scaler.transform(X)
    prob = float(model.predict(X, verbose=0)[0][0])

    potable = prob >= 0.5
    label = "Safe to drink (Potable)" if potable else "Not safe to drink (Not Potable)"
    confidence = prob if potable else 1 - prob
    return render_template("result.html", label=label, potable=potable,
                           prob=round(prob * 100, 2),
                           confidence=round(confidence * 100, 2),
                           inputs=list(zip([f["label"] for f in FEATURES], values)))


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
