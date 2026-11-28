"""Entraîne le modèle audio sur RAVDESS (Audio_Speech_Actors_01-24).
Usage : python train_audio.py chemin/vers/RAVDESS
Séparation par acteur (1-20 train, 21-24 test) pour éviter la fuite de locuteur."""
import sys, glob, os, joblib, numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix
from emotion_system import audio_features, MODELS

CODE = {"01": "neutral", "02": "neutral", "03": "happy", "04": "sad",
        "05": "angry", "06": "fear", "07": None, "08": "surprise"}  # 07 = dégoût, ignoré
root = sys.argv[1]
X, y, actors = [], [], []
for f in glob.glob(os.path.join(root, "**", "*.wav"), recursive=True):
    parts = os.path.basename(f).split(".")[0].split("-")
    lab = CODE.get(parts[2])
    if lab is None: continue
    X.append(audio_features(f)); y.append(lab); actors.append(int(parts[6]))
X, y, actors = np.array(X), np.array(y), np.array(actors)
tr, te = actors <= 20, actors > 20
model = make_pipeline(StandardScaler(), SVC(C=10, probability=True, class_weight="balanced"))
model.fit(X[tr], y[tr])
pred = model.predict(X[te])
print(classification_report(y[te], pred)); print(confusion_matrix(y[te], pred))
model.fit(X, y)  # modèle final sur toutes les données
os.makedirs(MODELS, exist_ok=True)
joblib.dump(model, os.path.join(MODELS, "audio.joblib"))
