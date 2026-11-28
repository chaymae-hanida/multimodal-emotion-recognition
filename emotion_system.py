"""Noyau du système : extraction de caractéristiques, prédiction par modalité, fusion."""
import numpy as np, joblib, os

LABELS = ["neutral", "happy", "sad", "angry", "fear", "surprise"]
MODELS = os.path.join(os.path.dirname(__file__), "models")

def to_vec(d):
    v = np.array([d.get(l, 0.0) for l in LABELS], dtype=float)
    s = v.sum()
    return v / s if s > 0 else np.ones(len(LABELS)) / len(LABELS)

# ---------- AUDIO ----------
def audio_features(path, sr=22050):
    import librosa
    y, sr = librosa.load(path, sr=sr, duration=4)
    y, _ = librosa.effects.trim(y, top_db=25)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    mel = librosa.feature.melspectrogram(y=y, sr=sr)
    zcr = librosa.feature.zero_crossing_rate(y)
    rms = librosa.feature.rms(y=y)
    feats = [mfcc, chroma, librosa.power_to_db(mel), zcr, rms]
    return np.concatenate([np.r_[f.mean(axis=1), f.std(axis=1)] for f in feats])

def predict_audio(path):
    m = joblib.load(os.path.join(MODELS, "audio.joblib"))
    p = m.predict_proba([audio_features(path)])[0]
    return to_vec(dict(zip(m.classes_, p)))

# ---------- TEXTE ----------
def predict_text(text):
    m = joblib.load(os.path.join(MODELS, "text.joblib"))
    p = m.predict_proba([text])[0]
    return to_vec(dict(zip(m.classes_, p)))

# ---------- VISAGE ----------
def predict_face(image_path_or_array):
    from deepface import DeepFace
    r = DeepFace.analyze(image_path_or_array, actions=["emotion"], enforce_detection=False)
    e = r[0]["emotion"] if isinstance(r, list) else r["emotion"]
    return to_vec({k: v for k, v in e.items() if k in LABELS})

# ---------- FUSION (tardive, pondérée) ----------
DEFAULT_W = {"audio": 0.35, "text": 0.30, "face": 0.35}

def fuse(probs, weights=None):
    """probs : dict modalité -> vecteur de probabilités (ordre LABELS). Modalités absentes ignorées."""
    w = weights or DEFAULT_W
    num = sum(w[k] * v for k, v in probs.items())
    den = sum(w[k] for k in probs)
    f = num / den
    return f / f.sum()

def top(p):
    i = int(np.argmax(p)); return LABELS[i], float(p[i])
