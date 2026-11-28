Système intelligent de reconnaissance multimodale des émotions

Projet de Master MLAIM (USMBA, Fès) — Chaymae Hanida

Système qui reconnaît une émotion à partir de trois modalités : la voix, le texte et le visage. Les prédictions de chaque modalité sont combinées par une fusion tardive pondérée, puis présentées dans une interface web Streamlit.

Démo

Émotions reconnues

neutral, happy, sad, angry, fear, surprise

Architecture
Modalité	Modèle	Données
Audio	MFCC + chroma + mel + ZCR + RMS → SVM (noyau RBF)	RAVDESS
Texte	TF-IDF (1-2 grammes) → régression logistique	dair-ai/emotion
Visage	DeepFace (CNN pré-entraîné)	modèle pré-entraîné

Chaque branche produit un vecteur de probabilités sur les 6 classes. La fusion calcule une moyenne pondérée de ces vecteurs (poids réglables dans l'interface, par défaut audio 0,35 / texte 0,30 / visage 0,35).

Données
Jeu de données	Taille	Utilisation
dair-ai/emotion	16 000 phrases (train), 2 000 (test)	modèle texte
RAVDESS (parole)	1 440 fichiers, 24 acteurs → 1 248 après retrait de la classe « disgust »	modèle audio

Pour l'audio, la séparation est faite par acteur (acteurs 1 à 20 pour l'entraînement : 1 040 fichiers ; acteurs 21 à 24 pour le test : 208 fichiers) afin d'éviter la fuite de locuteur. Les classes « calm » et « neutral » sont fusionnées.

Résultats
Modalité	Exactitude (test)	F1 macro
Texte	90 %	0,85
Audio	53 %	0,52
Texte : meilleurs résultats sur happy (F1 0,94) et sad (0,90) ; la classe surprise est la plus faible (0,72), car peu représentée (66 exemples de test).
Audio : sad est souvent confondu avec neutral, fear avec happy, surprise avec angry. Ces émotions ont des profils vocaux proches.
Fusion : évaluée de façon qualitative dans la démo (les jeux de données ne sont pas alignés entre modalités).
Installation
bash
python -m venv venv
venv\Scripts\activate        # Windows (Linux/Mac : source venv/bin/activate)
pip install -r requirements.txt
Utilisation
Entraîner le modèle texte (le jeu de données se télécharge automatiquement) :
bash
python train_text.py
Télécharger RAVDESS « Audio_Speech_Actors_01-24 » (Zenodo, record 1188976), puis :
bash
python train_audio.py chemin/vers/RAVDESS
Lancer la démonstration :
bash
streamlit run app.py

Les modèles sont enregistrés dans le dossier models/ (non versionné).

Structure du dépôt
emotion_system.py   # extraction de caractéristiques, prédictions, fusion
train_text.py       # entraînement du modèle texte
train_audio.py      # entraînement du modèle audio
app.py              # interface Streamlit
requirements.txt
Limites
Les jeux de données ne sont pas alignés (même personne avec voix, texte et visage) : la fusion n'est pas évaluée quantitativement. Une évaluation rigoureuse nécessiterait CMU-MOSEI ou IEMOCAP.
RAVDESS est un corpus joué par des acteurs : les performances en conditions réelles seront plus faibles.
Le modèle texte ne connaît pas la classe neutral.
Le modèle texte fonctionne en anglais uniquement.
Perspectives

wav2vec2 pour l'audio, DistilRoBERTa pour le texte, apprentissage des poids de fusion, fusion par attention, traitement vidéo en temps réel.

Références
Livingstone & Russo (2018), The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS), PLOS ONE.
Saravia et al. (2018), CARER: Contextualized Affect Representations for Emotion Recognition, EMNLP (jeu dair-ai/emotion).
Serengil & Ozpinar, DeepFace, bibliothèque d'analyse faciale.
