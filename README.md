# Système intelligent de reconnaissance multimodale des émotions

Architecture : trois branches indépendantes (audio, texte, visage) → vecteurs de probabilités sur 6 classes
(neutral, happy, sad, angry, fear, surprise) → **fusion tardive pondérée** → décision + interface Streamlit.

| Modalité | Modèle | Données |
|---|---|---|
| Audio | MFCC + chroma + mel + ZCR + RMS → SVM (RBF) | RAVDESS |
| Texte | TF-IDF (1-2 grammes) → régression logistique | dair-ai/emotion |
| Visage | DeepFace (CNN pré-entraîné) | pré-entraîné |

## Installation
```
python -m venv venv
venv\Scripts\activate        # Windows  (Linux/Mac : source venv/bin/activate)
pip install -r requirements.txt
```
## Entraînement
1. Télécharger RAVDESS « Audio_Speech_Actors_01-24 » (Zenodo, record 1188976) et le dézipper.
2. `python train_text.py`
3. `python train_audio.py chemin\vers\RAVDESS`
## Lancement
`streamlit run app.py`

## Limites à mentionner dans le rapport
- Les datasets utilisés ne sont pas alignés (une même personne avec voix + texte + visage) : l'évaluation de la
  fusion est qualitative. Pour une évaluation quantitative rigoureuse : CMU-MOSEI ou IEMOCAP.
- RAVDESS est un corpus joué (acteurs) : la performance réelle sera plus faible.
- Les classes « calm » (→ neutral) et « disgust » (ignorée) sont harmonisées entre modalités.
- Améliorations : wav2vec2 pour l'audio, DistilRoBERTa pour le texte, apprentissage des poids de fusion.
