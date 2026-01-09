from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import pickle
import re

# ----------------------------
# Load Model and Vectorizer
# ----------------------------
model = pickle.load(open("suicide_model.pkl", "rb"))
vectorizer = pickle.load(open("tfidf_vectorizer.pkl", "rb"))

# ----------------------------
# Create FastAPI App
# ----------------------------
app = FastAPI(title="Suicidal Tweet Detection API")

# ----------------------------
# CORS CONFIGURATION
# ----------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # allow all (safe for dev)
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ----------------------------
# Request Body Schema
# ----------------------------
class TweetRequest(BaseModel):
    tweet: str

# ----------------------------
# Text Cleaning Function
# ----------------------------
def clean_tweet(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#\w+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    return text

# ----------------------------
# Root Endpoint (Optional)
# ----------------------------
@app.get("/")
def home():
    return {"message": "Backend is running successfully"}

# ----------------------------
# Prediction Endpoint
# ----------------------------
@app.post("/predict")
def predict(data: TweetRequest):
    cleaned_text = clean_tweet(data.tweet)
    vectorized_text = vectorizer.transform([cleaned_text])

    prediction = model.predict(vectorized_text)[0]
    confidence = model.predict_proba(vectorized_text)[0][prediction]

    label = (
        "Potential Suicide Tweet"
        if prediction == 1
        else "Not a Suicide Tweet"
    )

    return {
        "prediction": label,
        "confidence": round(confidence * 100, 2)
    }

