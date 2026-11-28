"""Entraîne le modèle texte (dataset dair-ai/emotion, téléchargé automatiquement)."""
import joblib
from datasets import load_dataset
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from emotion_system import MODELS
import os

MAP = {"sadness": "sad", "joy": "happy", "love": "happy", "anger": "angry", "fear": "fear", "surprise": "surprise"}
ds = load_dataset("dair-ai/emotion")
names = ds["train"].features["label"].names
def prep(split): return list(ds[split]["text"]), [MAP[names[i]] for i in ds[split]["label"]]
Xtr, ytr = prep("train"); Xte, yte = prep("test")
model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                      LogisticRegression(max_iter=2000, class_weight="balanced"))
model.fit(Xtr, ytr)
print(classification_report(yte, model.predict(Xte)))
os.makedirs(MODELS, exist_ok=True)
joblib.dump(model, os.path.join(MODELS, "text.joblib"))
