---
title: Water Potability Predictor
emoji: 💧
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# 💧 Water Potability Predictor (ANN + Flask)

A web app that predicts whether a water sample is safe to drink, using an Artificial Neural Network
trained on the Kaggle **Water Quality (Potability)** dataset.

- **Dataset:** https://www.kaggle.com/datasets/adityakadiwal/water-potability
- **Problem:** Binary classification (Potability: 0 = not safe, 1 = safe)
- **Model:** Keras ANN (9 inputs → 16 → 8 → 1 sigmoid)
- **Preprocessing:** median imputation + standard scaling (saved as `imputer.pkl`, `scaler.pkl`)

## Project structure
```
app.py              Flask application
templates/          HTML pages (home, form, result)
static/style.css    Styling
model/              water_ann_model.keras, scaler.pkl, imputer.pkl
requirements.txt    Python dependencies
Dockerfile          Deployment config (Hugging Face Docker Space)
```

## Installation and running locally
```bash
git clone <YOUR_GITHUB_REPO_URL>
cd water-potability-flask
python -m venv venv
venv\Scripts\activate        # Windows  (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
python app.py
```
Open http://127.0.0.1:5000 in your browser.

## How to use
1. Click **Start Prediction** on the home page.
2. Enter the nine water measurements (pH, Hardness, Solids, Chloramines, Sulfate,
   Conductivity, Organic Carbon, Trihalomethanes, Turbidity).
3. Click **Predict** to see the predicted class and probability.

## How prediction works
Form input → validation → impute → scale (same objects as training) → ANN → sigmoid probability →
class (≥ 0.5 = potable) → shown on the result page.

## Disclaimer
Educational project only. Not for real drinking-water safety decisions.

## Author
<Rabia Abbasi> – <24108269>
