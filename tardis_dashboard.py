import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="TARDIS Dashboard", layout="wide")

st.sidebar.title("Navigation")
page = st.sidebar.radio("Aller à", ["Dashboard", "Prédiction", "À propos"])

@st.cache_data
def load_data():
    return pd.read_csv("cleaned_dataset.csv")

@st.cache_resource
def load_model():
    return joblib.load("model.pkl")

df = load_data()

if page == "Dashboard":
    st.title("📊 Dashboard TARDIS")

    st.subheader("Aperçu des données")
    st.dataframe(df.head())

    st.subheader("Statistiques clés")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Nombre de lignes", df.shape[0])
    with col2:
        st.metric("Nombre de colonnes", df.shape[1])
    with col3:
        st.metric("Valeurs manquantes", df.isna().sum().sum())

    st.subheader("Description du dataset")
    st.write(df.describe())

elif page == "Prédiction":
    st.title("🤖 Module de prédiction")

    model = load_model()

    st.subheader("Filtres interactifs")
    if "age" in df.columns:
        age_min, age_max = st.slider(
            "Filtrer par âge",
            int(df["age"].min()),
            int(df["age"].max()),
            (20, 50)
        )
        df_filtered = df[(df["age"] >= age_min) & (df["age"] <= age_max)]
    else:
        df_filtered = df

    st.dataframe(df_filtered.head())

    st.subheader("Faire une prédiction")
    inputs = {}
    for col in df_filtered.select_dtypes(include=["int64", "float64"]).columns[:3]:
        inputs[col] = st.number_input(f"{col}", value=float(df[col].mean()))

    if st.button("Prédire"):
        input_df = pd.DataFrame([inputs])
        prediction = model.predict(input_df)
        st.success(f"Résultat de la prédiction : {prediction[0]}")

elif page == "À propos":
    st.title("ℹ️ À propos")
    st.write("Projet TARDIS — Analyse de données et prédiction.")