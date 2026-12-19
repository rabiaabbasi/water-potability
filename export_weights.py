import joblib
import numpy as np
import pandas as pd
from tensorflow import keras

model = keras.models.load_model("model/water_ann_model.keras")
imputer = joblib.load("model/imputer.pkl")
scaler = joblib.load("model/scaler.pkl")

params = {
    "medians": imputer.statistics_,
    "mean": scaler.mean_,
    "scale": scaler.scale_,
}
dense = [l for l in model.layers if len(l.get_weights()) == 2]
for i, layer in enumerate(dense):
    W, b = layer.get_weights()
    params[f"W{i}"] = W
    params[f"b{i}"] = b
params["n_layers"] = len(dense)
np.savez("model/ann_params.npz", **params)
print("Saved model/ann_params.npz with", len(dense), "dense layers")

# Check: NumPy result must match Keras result
cols = ["ph", "Hardness", "Solids", "Chloramines", "Sulfate", "Conductivity",
        "Organic_carbon", "Trihalomethanes", "Turbidity"]
sample = pd.DataFrame([[7, 200, 20000, 7, 330, 420, 14, 66, 4]], columns=cols)
x = scaler.transform(imputer.transform(sample))
keras_p = float(model.predict(x, verbose=0)[0][0])

v = (np.array(sample.values[0], dtype=float) - params["mean"]) / params["scale"]
for i in range(len(dense)):
    v = v @ params[f"W{i}"] + params[f"b{i}"]
    v = np.maximum(v, 0) if i < len(dense) - 1 else 1 / (1 + np.exp(-v))
print("Keras probability :", round(keras_p, 6))
print("NumPy probability :", round(float(v[0]), 6))