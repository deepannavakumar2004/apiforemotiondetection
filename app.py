from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import joblib
import json

# create app
app = FastAPI()

# enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # allow all origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# load model and vectorizer
model = joblib.load("emotion_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

# load labels
labels = json.load(open("labels.json"))

# input format
class TextInput(BaseModel):
    text: str

# home route
@app.get("/")
def home():
    return {"message": "Emotion Detection API Running"}

# prediction route
@app.post("/predict")
def predict_emotion(data: TextInput):

    X = vectorizer.transform([data.text])

    prediction = model.predict(X)[0]

    emotion = labels[prediction]

    return {
        "text": data.text,
        "emotion": emotion
    }