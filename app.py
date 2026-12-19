import os
import numpy as np
from flask import Flask, render_template, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")

app = Flask(__name__)

# Load trained ANN parameters and training-time preprocessing values
params = np.load(os.path.join(MODEL_DIR, "ann_params.npz"))
MEDIANS, MEAN, SCALE = params["medians"], params["mean"], params["scale"]
N_LAYERS = int(params["n_layers"])
LAYERS = [(params[f"W{i}"], params[f"b{i}"]) for i in range(N_LAYERS)]

# Feature ORDER must be identical to the training data columns
FEATURES = [
    {"name": "ph",              "label": "pH",                      "hint": "0 - 14, e.g. 7.0"},
    {"name": "Hardness",        "label": "Hardness (mg/L)",         "hint": "e.g. 196"},
    {"name": "Solids",          "label": "Solids / TDS (ppm)",      "hint": "e.g. 20000"},
    {"name": "Chloramines",     "label": "Chloramines (ppm)",       "hint": "e.g. 7"},
    {"name": "Sulfate",         "label": "Sulfate (mg/L)",          "hint": "e.g. 333"},
    {"name": "Conductivity",    "label": "Conductivity (μS/cm)",    "hint": "e.g. 420"},
    {"name": "Organic_carbon",  "label": "Organic Carbon (ppm)",    "hint": "e.g. 14"},
    {"name": "Trihalomethanes", "label": "Trihalomethanes (μg/L)",  "hint": "e.g. 66"},
    {"name": "Turbidity",       "label": "Turbidity (NTU)",         "hint": "e.g. 4"},
]


def predict_proba(values):
    """Impute -> scale -> ANN forward pass (ReLU hidden layers, sigmoid output)."""
    x = np.array(values, dtype=float)
    x = np.where(np.isnan(x), MEDIANS, x)
    x = (x - MEAN) / SCALE
    for i, (W, b) in enumerate(LAYERS):
        x = x @ W + b
        x = np.maximum(x, 0) if i < N_LAYERS - 1 else 1 / (1 + np.exp(-x))
    return float(x[0])


def validate(form):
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

    prob = predict_proba(values)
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