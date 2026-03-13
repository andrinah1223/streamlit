import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression

# -----------------------
# entraîner le modèle
# -----------------------
train_data = pd.read_csv("ex2data1.txt", header=None)

X_train = train_data[[0,1]]
y_train = train_data[2]

model = LogisticRegression()
model.fit(X_train, y_train)

# -----------------------
# interface streamlit
# -----------------------
st.title("Prédiction Admission Étudiant")

st.write("Importer un fichier contenant les scores des examens")

uploaded_file = st.file_uploader(
    "Importer fichier",
    type=["csv","xlsx","txt"]
)

# -----------------------
# lire le fichier
# -----------------------
if uploaded_file is not None:

    if uploaded_file.name.endswith(".csv"):
        data = pd.read_csv(uploaded_file)

    elif uploaded_file.name.endswith(".xlsx"):
        data = pd.read_excel(uploaded_file)

    else:
        data = pd.read_csv(uploaded_file)

    st.write("Données importées")
    st.dataframe(data)

    # choisir colonnes
    exam1_col = st.selectbox("Colonne Exam 1", data.columns)
    exam2_col = st.selectbox("Colonne Exam 2", data.columns)

    # prédiction
    if st.button("Prédire"):

        X_new = data[[exam1_col, exam2_col]]

        predictions = model.predict(X_new)

        # convertir 0 / 1 en texte
        data["Résultat"] = ["Admis" if p == 1 else "Non admis" for p in predictions]

        # probabilité
        proba = model.predict_proba(X_new)
        data["Probabilité admission (%)"] = (proba[:,1] * 100).round(2)

        st.write("Résultats des prédictions")
        st.dataframe(data)

        # téléchargement
        csv = data.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Télécharger les résultats",
            csv,
            "predictions.csv",
            "text/csv"
        )