from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "messages.csv"

def load_data():
    data = pd.read_csv(DATA_PATH)
    data = data.dropna(subset=["message", "label"])
    data["message"] = data["message"].astype(str)
    data["label"] = data["label"].astype(str).str.lower().str.strip()
    data = data[data["label"].isin(["spam", "ham"])]
    return data

def train_model():
    data = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        data["message"], data["label"],
        test_size=0.25, random_state=42, stratify=data["label"]
    )
    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", MultinomialNB())
    ])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(
        y_test, predictions, output_dict=True, zero_division=0
    )
    matrix = confusion_matrix(y_test, predictions, labels=["ham", "spam"])
    return model, accuracy, report, matrix, len(data)

def predict_message(model, message):
    return model.predict([message])[0]
