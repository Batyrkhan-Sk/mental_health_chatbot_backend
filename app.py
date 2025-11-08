from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import re
import numpy as np
from scipy.sparse import hstack, csr_matrix
from fastapi.middleware.cors import CORSMiddleware

best_model = joblib.load("linear_svm_mental_health.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")
keyword_list = joblib.load("keyword_list.pkl")

app = FastAPI(title="Mental Health Chatbot")

origins = [
    "http://localhost:3000",
    "http://127.0.0.1:3000"
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class UserMessage(BaseModel):
    message: str


def clean_text(text):
    text = str(text).lower()
    text = text.replace("wanna", "want to").replace("cant", "can't")
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def keyword_features(text):
    return [1 if kw in text else 0 for kw in keyword_list]


def predict_status(text):
    clean = clean_text(text)
    tfidf_vec = vectorizer.transform([clean])
    keyword_vec = np.array(keyword_features(clean)).reshape(1, -1)
    features = hstack([tfidf_vec, csr_matrix(keyword_vec)])
    return best_model.predict(features)[0]

def chatbot_response(text):
    status = predict_status(text)
    if status in ["Suicidal","Depression","Anxiety","Stress","Bipolar","Personality disorder"]:
        return f"I see you might be experiencing {status}. Please consider talking to a mental health professional."
    else:
        return "Thank you for sharing! Remember to take care of your mental health."


@app.post("/predict")
def get_response(user_message: UserMessage):
    response = chatbot_response(user_message.message)
    return {"response": response}

@app.get("/health")
def health_check():
    return {"status": "ok", "message": "Mental Health Chatbot API is running"}

@app.post("/resources")
def get_resources(user_message: UserMessage):
    status = predict_status(user_message.message)

    resources_dict = {
        "Suicidal": [
            "https://www.telefon150.kz/"
        ],
        "Depression": [
            "https://www.nimh.nih.gov/health/topics/depression",
            "https://www.psychiatry.org/patients-families/depression"
        ],
        "Anxiety": [
            "https://adaa.org/finding-help",
            "https://www.nimh.nih.gov/health/topics/anxiety-disorders"
        ],
        "Stress": [
            "https://www.apa.org/topics/stress",
            "https://www.helpguide.org/articles/stress/stress-management.htm"
        ],
        "Bipolar": [
            "https://www.nimh.nih.gov/health/topics/bipolar-disorder",
            "https://www.webmd.com/bipolar-disorder/default.htm"
        ],
        "Personality disorder": [
            "https://www.nimh.nih.gov/health/topics/personality-disorders",
            "https://www.psychiatry.org/patients-families/personality-disorders"
        ],
        "Normal": [
            "https://www.mentalhealth.gov/",
            "https://www.healthyplace.com/"
        ]
    }

    resources = resources_dict.get(status, resources_dict["Normal"])
    return {"status": status, "resources": resources}
