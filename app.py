from fastapi import FastAPI
import joblib
import numpy as np

app = FastAPI()

model = joblib.load("url_rf_model.pkl")

def extract_features(url: str):
    return np.array([
        len(url),
        url.count('.'),
        url.count('/'),
        url.count('-'),
        url.count('@'),
        url.count('?'),
        url.count('='),
        url.count('http'),
        url.count('https'),
        url.count('www'),
    ]).reshape(1, -1)

@app.get("/")
def home():
    return {"status": "running"}

@app.get("/predict")
def predict(url: str):
    features = extract_features(url)
    pred = model.predict(features)[0]
    return {"prediction": int(pred)}
