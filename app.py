"""Démo Streamlit : streamlit run app.py"""
import streamlit as st, tempfile, os, numpy as np
import matplotlib.pyplot as plt
from emotion_system import *

st.set_page_config(page_title="Reconnaissance multimodale des émotions", layout="wide")
st.title("Reconnaissance multimodale des émotions")
st.caption("Fusion tardive : voix + texte + visage")

with st.sidebar:
    st.header("Poids de fusion")
    w = {"audio": st.slider("Audio", 0.0, 1.0, 0.35), "text": st.slider("Texte", 0.0, 1.0, 0.30),
         "face": st.slider("Visage", 0.0, 1.0, 0.35)}

c1, c2, c3 = st.columns(3)
audio = c1.file_uploader("Audio (.wav)", type=["wav"])
text = c2.text_area("Texte (en anglais)")
img = c3.camera_input("Visage") or c3.file_uploader("…ou image", type=["jpg", "png"])

if st.button("Analyser"):
    probs = {}
    if audio:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as t:
            t.write(audio.read()); probs["audio"] = predict_audio(t.name)
    if text.strip(): probs["text"] = predict_text(text)
    if img:
        import cv2
        arr = cv2.imdecode(np.frombuffer(img.getvalue(), np.uint8), 1)
        probs["face"] = predict_face(arr)
    if not probs:
        st.warning("Fournissez au moins une modalité.")
    else:
        used = {k: w[k] for k in probs if w[k] > 0} or {k: 1 for k in probs}
        f = fuse({k: v for k, v in probs.items() if k in used}, used)
        lab, conf = top(f)
        st.success(f"Émotion prédite : **{lab}** ({conf:.0%})")
        fig, ax = plt.subplots(figsize=(8, 3.5)); x = np.arange(len(LABELS)); bw = 0.2
        for i, (k, v) in enumerate({**probs, "fusion": f}.items()):
            ax.bar(x + i * bw, v, bw, label=k)
        ax.set_xticks(x + bw); ax.set_xticklabels(LABELS); ax.legend(); st.pyplot(fig)
