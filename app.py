from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI(title="Malicious URL ML Service")

# Load model once at startup
model = joblib.load("url_rf_model.pkl")


# -------- Feature extractor (VERY IMPORTANT) --------
# This MUST be same logic you used during training
def extract_features(url: str):
    return [
        len(url),
        url.count('.'),
        url.count('-'),
        url.count('@'),
        url.count('?'),
        url.count('%'),
        url.count('='),
        url.count('http'),
        url.count('https'),
        url.count('www'),
        url.count('/'),
        url.count('//'),
        sum(c.isdigit() for c in url),
    ]


class UrlRequest(BaseModel):
    url: str


@app.get("/")
def home():
    return {"status": "ML URL Detection Service Running"}


@app.post("/predict")
def predict(req: UrlRequest):
    features = extract_features(req.url)
    arr = np.array(features).reshape(1, -1)

    prediction = model.predict(arr)[0]

    return {
        "url": req.url,
        "prediction": "Malicious" if prediction == 1 else "Safe"
    }
