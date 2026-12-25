from io import BytesIO
from datetime import datetime
from xml.sax.saxutils import escape

from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import simpleSplit



import plotly.express as px
import streamlit as st
import pandas as pd
import numpy as np
import cloudpickle
from pathlib import Path

from sklearn.metrics.pairwise import cosine_similarity

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "anime_models.pkl"
OUTPUT_DIR = PROJECT_DIR / "outputs"


def generer_pdf(nom, anime, note, classe, probabilite):

    buffer = BytesIO()

    pdf = canvas.Canvas(buffer, pagesize=A4)

    # Titre
    pdf.setFillColorRGB(0.30, 0.15, 0.50)
    pdf.setFont("Helvetica-Bold", 24)
    pdf.drawString(50, 790, "Anime Insight AI")

    pdf.setFont("Helvetica", 14)
    pdf.drawString(50, 760, "Rapport de prédiction personnalisée")

    pdf.setFillColorRGB(0, 0, 0)
    pdf.setFont("Helvetica", 10)

    pdf.drawString(
        50, 730,
        "Date : " + datetime.now().strftime("%d/%m/%Y")
    )

    # Informations de l'anime
    pdf.setFont("Helvetica-Bold", 14)
    pdf.drawString(50, 690, "1. Caractéristiques de l'anime")

    pdf.setFont("Helvetica", 12)

    informations = [
        f"Nom : {nom or 'Anime personnalisé'}",
        f"Genres : {anime['Genres']}",
        f"Type : {anime['Type']}",
        f"Épisodes : {anime['Episodes']}",
        f"Durée : {anime['Duration_min']} minutes",
        f"Année : {anime['Year']}",
        f"Source : {anime['Source']}",
        f"Studio : {anime['Studios']}",
        f"Public cible : {anime['Rating']}"
    ]

    y = 660

    for information in informations:

        lignes = simpleSplit(
            information, "Helvetica", 12, 490
        )

        for ligne in lignes:
            pdf.drawString(50, y, ligne)
            y -= 16

        y -= 8

    # Résultats
    y -= 15

    pdf.setFont("Helvetica-Bold", 14)
    pdf.drawString(50, y, "2. Résultats de la prédiction")

    y -= 35

    pdf.setFont("Helvetica", 12)

    appreciation = (
        "Élevée" if classe == 1 else "Faible"
    )

    pdf.drawString(
        50, y,
        f"Note prédite : {note:.2f}/10"
    )

    pdf.drawString(
        50, y - 25,
        f"Appréciation : {appreciation}"
    )

    pdf.drawString(
        50, y - 50,
        f"Probabilité d'appréciation élevée : {probabilite * 100:.2f}%"
    )

    # Pied de page
    pdf.setFont("Helvetica", 9)
    pdf.drawString(
        50, 80,
        "Projet Machine Learning - Université Cadi Ayyad - FSSM"
    )

    pdf.drawString(
        50, 65,
        "Réalisé par Marieme AMZIL et Mustapha ELAABDANI"
    )

    pdf.save()

    buffer.seek(0)

    return buffer.getvalue()

# Configuration de la page
st.set_page_config(
    page_title="Anime Insight AI",
    page_icon="🎌",
    layout="wide"
)

# Style de l'interface
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #0d0b18, #191228);
    color: #f5f3ff;
}

[data-testid="stSidebar"] {
    background-color: #171126;
}

h1, h2, h3 {
    color: #c4b5fd !important;
}

[data-testid="stMetric"] {
    background-color: #241a38;
    padding: 18px;
    border-radius: 14px;
    border: 1px solid #49346b;
}

.stButton > button {
    background: linear-gradient(90deg, #7c3aed, #9333ea);
    color: white;
    border: none;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)


# Chargement des modèles sauvegardés
@st.cache_resource
def charger_modeles():

    with MODEL_PATH.open("rb") as fichier:
        return cloudpickle.load(fichier)


if not MODEL_PATH.is_file():
    st.error(
        "Modèles introuvables. Exécutez Anime_ML.ipynb pour créer "
        "models/anime_models.pkl. Consultez le README pour les étapes."
    )
    st.stop()

bundle = charger_modeles()

classifier = bundle["classifier"]
regressor = bundle["regressor"]
df = bundle["catalogue"]
X_rec = bundle["X_rec"]
features = bundle["features"]


# Affichage des posters
def afficher_image(anime):

    url = anime.get("Image URL", "")

    if isinstance(url, str) and url.startswith(("https://", "http://")):
        st.image(url, width=190)
    else:
        st.caption("Affiche non disponible")


# Création des titres affichés dans les listes
titres = (
    df["Name"].fillna("Sans titre").astype(str)
    + " | "
    + df["English name"].fillna("").astype(str)
).tolist()


# Menu principal
st.sidebar.title("🎌 Anime Insight AI")

page = st.sidebar.radio(
    "Navigation",
    [
        "Accueil",
        "Catalogue",
        "Prédiction",
        "Prédiction personnalisée",
        "Recommandations",
        "Dashboard"
    ]
)

st.sidebar.divider()

st.sidebar.caption("Réalisé par :")
st.sidebar.write("Marieme AMZIL")
st.sidebar.write("Mustapha ELAABDANI")

st.sidebar.caption("Master ISI et SMA")
st.sidebar.caption("Université Cadi Ayyad - FSSM")


# PAGE ACCUEIL
if page == "Accueil":

    st.title("🎌 Anime Insight AI")

    st.write(
        "Analyse et prédiction de l’appréciation des anime "
        "grâce au Machine Learning."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Anime disponibles", len(df))

    c2.metric("Anime notés", df["Score"].notna().sum())

    c3.metric(
        "Score moyen",
        round(df["Score"].mean(), 2)
    )

    st.subheader("Découvrir les anime les mieux notés")

    top = df.nlargest(5, "Score")

    colonnes = st.columns(5)

    for col, (_, anime) in zip(colonnes, top.iterrows()):

        with col:
            afficher_image(anime)
            st.write(anime["Name"])
            st.caption(f"⭐ {anime['Score']}/10")


# PAGE PREDICTION


# PAGE CATALOGUE
elif page == "Catalogue":

    st.title("🎬 Catalogue des anime")

    recherche = st.text_input(
        "Rechercher un anime",
        placeholder="Naruto, One Piece, Demon Slayer..."
    )

    genres_disponibles = sorted(
        df["Genres"]
        .dropna()
        .str.split(",")
        .explode()
        .str.strip()
        .unique()
    )

    c1, c2, c3 = st.columns(3)

    with c1:

        genre_filtre = st.selectbox(
            "Genre",
            ["Tous"] + genres_disponibles
        )

    with c2:

        type_filtre = st.selectbox(
            "Type",
            ["Tous"] +
            sorted(df["Type"].dropna().unique())
        )

    with c3:

        note_min = st.slider(
            "Note minimale",
            0.0, 10.0, 0.0, 0.5
        )

    c4, c5 = st.columns(2)

    with c4:

        annee_filtre = st.selectbox(
            "Année de diffusion",
            ["Toutes"] +
            sorted(
                df["Year"].dropna().astype(int).unique(),
                reverse=True
            )
        )

    with c5:

        studio_filtre = st.selectbox(
            "Studio",
            ["Tous"] +
            sorted(df["Studios"].dropna().unique())
        )

    # Application des filtres
    catalogue = df.copy()

    if recherche:

        catalogue = catalogue[
            catalogue["Name"].str.contains(
                recherche,
                case=False,
                na=False,
                regex=False
            )
            |
            catalogue["English name"].str.contains(
                recherche,
                case=False,
                na=False,
                regex=False
            )
        ]

    if genre_filtre != "Tous":

        catalogue = catalogue[
            catalogue["Genres"].fillna("").apply(
                lambda x: genre_filtre in
                [g.strip() for g in x.split(",")]
            )
        ]

    if type_filtre != "Tous":

        catalogue = catalogue[
            catalogue["Type"] == type_filtre
        ]

    if note_min > 0:

        catalogue = catalogue[
            catalogue["Score"] >= note_min
        ]

    if annee_filtre != "Toutes":

        catalogue = catalogue[
            catalogue["Year"] == annee_filtre
        ]

    if studio_filtre != "Tous":

        catalogue = catalogue[
            catalogue["Studios"] == studio_filtre
        ]

    catalogue = catalogue.sort_values(
        "Score",
        ascending=False
    )

    st.write(f"**{len(catalogue)} anime trouvés**")

    if len(catalogue) == 0:

        st.warning("Aucun anime ne correspond aux filtres.")

    else:

        # Pagination
        taille_page = 12

        total_pages = (
            len(catalogue) + taille_page - 1
        ) // taille_page

        numero = st.selectbox(
            "Page du catalogue",
            range(1, total_pages + 1)
        )

        debut = (numero - 1) * taille_page
        fin = debut + taille_page

        selection = catalogue.iloc[debut:fin]

        colonnes = st.columns(4)

        for position, (_, anime) in enumerate(
            selection.iterrows()
        ):

            with colonnes[position % 4]:

                with st.container(border=True):

                    afficher_image(anime)

                    st.subheader(anime["Name"])

                    st.caption(anime["Genres"])

                    st.write("Type :", anime["Type"])

                    if pd.notna(anime["Score"]):

                        st.write(
                            f"⭐ {anime['Score']}/10"
                        )

                    else:

                        st.caption("Note indisponible")

                    if pd.notna(anime["Year"]):

                        st.caption(
                            f"Année : {int(anime['Year'])}"
                        )

        st.caption(
            f"Page {numero} sur {total_pages}"
        )


elif page == "Prédiction":

    st.title("🔮 Prédiction de l'appréciation")

    i = st.selectbox(
        "Sélectionner un anime",
        options=range(len(df)),
        format_func=lambda i: titres[i]
    )

    anime = df.iloc[i]

    col1, col2 = st.columns([1, 3])

    with col1:
        afficher_image(anime)

    with col2:
        st.header(anime["Name"])
        st.write("Genres :", anime["Genres"])
        st.write("Type :", anime["Type"])
        st.write("Studio :", anime["Studios"])

    st.subheader("Caractéristiques utilisées")

    donnees = df.iloc[[i]][features]

    st.dataframe(
        donnees,
        hide_index=True
    )

    if st.button("Lancer la prédiction"):

        classe = classifier.predict(donnees)[0]

        proba = classifier.predict_proba(donnees)[0][1]

        note = regressor.predict(donnees)[0]

        c1, c2, c3 = st.columns(3)

        c1.metric("Classe prédite", int(classe))

        c2.metric(
            "Probabilité de la classe 1",
            f"{proba * 100:.2f} %"
        )

        c3.metric(
            "Note estimée",
            f"{note:.2f}/10"
        )

        if classe == 1:
            st.success("Anime prédit comme bien apprécié.")
        else:
            st.warning("Anime prédit avec une note inférieure à 7.")

        st.caption(
            "Ces résultats sont des estimations statistiques."
        )


# PAGE RECOMMANDATIONS
elif page == "Recommandations":

    st.title("✨ Recommandation d'anime")

    i = st.selectbox(
        "Choisir un anime",
        options=range(len(df)),
        format_func=lambda i: titres[i]
    )

    anime = df.iloc[i]

    c1, c2 = st.columns([1, 3])

    with c1:
        afficher_image(anime)

    with c2:
        st.header(anime["Name"])
        st.write("Genres :", anime["Genres"])
        st.write("Type :", anime["Type"])

    nombre = st.slider(
        "Nombre de recommandations",
        min_value=3,
        max_value=10,
        value=5
    )

    if st.button("Afficher les recommandations"):

        similarites = cosine_similarity(
            X_rec[i:i+1],
            X_rec
        ).ravel()

        ordre = np.argsort(
            -similarites,
            kind="stable"
        )

        top = ordre[ordre != i][:nombre]

        st.subheader("Anime similaires")

        for j in top:

            resultat = df.iloc[j]

            with st.container():

                col1, col2 = st.columns([1, 4])

                with col1:
                    afficher_image(resultat)

                with col2:
                    st.subheader(resultat["Name"])

                    st.write(resultat["Genres"])

                    st.caption(
                        f"Type : {resultat['Type']}"
                    )

                    if pd.notna(resultat["Score"]):
                        st.write(
                            f"⭐ Note : {resultat['Score']}/10"
                        )

                    st.write(
                        f"Similarité : {similarites[j]*100:.2f}%"
                    )

                    st.progress(
                        float(np.clip(similarites[j], 0, 1))
                    )

                st.divider()


elif page == "Dashboard":

    st.title("📊 Dashboard analytique")

    st.markdown("Analyse interactive du dataset des anime.")

    scores = pd.to_numeric(df["Score"], errors="coerce")
    df_notes = df.assign(Score=scores).dropna(subset=["Score"])

    # Indicateurs principaux

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total des anime", len(df))

    c2.metric("Anime notés", len(df_notes))

    c3.metric("Note moyenne", f"{scores.mean():.2f}/10")

    c4.metric("Anime avec une note ≥ 7", int((scores >= 7).sum()))

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        # Distribution des notes

        fig = px.histogram(
            df_notes,
            x="Score",
            nbins=30,
            title="Distribution des notes",
            color_discrete_sequence=["#9b72df"],
            template="plotly_dark"
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        # Répartition par type

        types = df["Type"].value_counts().reset_index()
        types.columns = ["Type", "Nombre"]

        fig = px.pie(
            types,
            names="Type",
            values="Nombre",
            hole=0.4,
            title="Répartition des anime par type",
            template="plotly_dark"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # Genres les plus représentés

    genres = (
        df["Genres"]
        .dropna()
        .str.split(",")
        .explode()
        .str.strip()
        .value_counts()
        .head(10)
        .reset_index()
    )

    genres.columns = ["Genre", "Nombre"]

    fig = px.bar(
        genres.sort_values("Nombre"),
        x="Nombre",
        y="Genre",
        orientation="h",
        color="Nombre",
        color_continuous_scale="Purples",
        title="Top 10 des genres les plus représentés",
        template="plotly_dark"
    )

    st.plotly_chart(fig, use_container_width=True)

    # Évolution de la production

    annees = (
        df["Year"]
        .dropna()
        .value_counts()
        .sort_index()
        .reset_index()
    )

    annees.columns = ["Année", "Nombre"]

    fig = px.line(
        annees,
        x="Année",
        y="Nombre",
        markers=True,
        title="Évolution de la production des anime",
        template="plotly_dark"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.subheader("🧪 Suivi des expériences MLflow")

    st.link_button(
        "Ouvrir MLflow",
        "http://localhost:5000"
    )
# PAGE PREDICTION PERSONNALISEE

if page == "Prédiction personnalisée":

    st.title("🔮 Prédiction personnalisée")

    st.write(
        "Imaginez un nouvel anime et prédisez "
        "sa note grâce au Machine Learning."
    )

    liste_genres = sorted({
        g.strip()
        for valeur in df["Genres"].dropna().astype(str)
        for g in valeur.split(",")
        if g.strip()
    })

    with st.form("form_anime_personnalise"):

        nom = st.text_input(
            "Nom de votre anime",
            placeholder="Exemple : Shadow Hunter"
        )

        col1, col2 = st.columns(2)

        with col1:

            genres = st.multiselect(
                "Genres",
                liste_genres
            )

            type_anime = st.selectbox(
                "Type",
                sorted(df["Type"].dropna().unique())
            )

            episodes = st.number_input(
                "Nombre d'épisodes",
                min_value=1,
                value=12
            )

            duree = st.number_input(
                "Durée par épisode (minutes)",
                min_value=1,
                value=24
            )

        with col2:

            annee = st.number_input(
                "Année de diffusion",
                min_value=1900,
                max_value=2100,
                value=2026
            )

            source = st.selectbox(
                "Source",
                sorted(df["Source"].dropna().unique())
            )

            studio = st.selectbox(
                "Studio",
                sorted(df["Studios"].dropna().unique())
            )

            rating = st.selectbox(
                "Public cible",
                sorted(df["Rating"].dropna().unique())
            )

        bouton = st.form_submit_button(
            "🚀 Lancer la prédiction",
            use_container_width=True
        )

    if bouton:

        if not genres:

            st.warning("Sélectionnez au moins un genre.")

        else:

            nouveau_anime = pd.DataFrame([{
                "Episodes": episodes,
                "Year": annee,
                "Duration_min": duree,
                "Type": type_anime,
                "Source": source,
                "Rating": rating,
                "Studios": studio,
                "Genres": ", ".join(genres)
            }])

            try:

                nouveau_anime = nouveau_anime[features]

                note = regressor.predict(nouveau_anime)[0]

                classe = classifier.predict(nouveau_anime)[0]

                indice = list(classifier.classes_).index(1)

                probabilite = classifier.predict_proba(
                    nouveau_anime
                )[0][indice]

                st.success("Prédiction réalisée avec succès !")

                st.subheader(nom or "Votre anime personnalisé")

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "⭐ Note prédite",
                    f"{note:.2f}/10"
                )

                c2.metric(
                    "Classification",
                    "Appréciation élevée" if classe == 1
                    else "Appréciation faible"
                )

                c3.metric(
                    "Probabilité d'appréciation élevée",
                    f"{probabilite * 100:.2f}%"
                )


                if (note >= 7) != (classe == 1):

                    st.info(
                        "Les modèles de classification et de régression "
                        "fournissent des résultats différents. "
                        "Cette différence s'explique par leurs méthodes "
                        "d'apprentissage distinctes."
                    )

                st.subheader("Caractéristiques de votre anime")

                st.dataframe(
                    nouveau_anime,
                    use_container_width=True
                )

                rapport_pdf = generer_pdf(
                    nom,
                    nouveau_anime.iloc[0],
                    note,
                    classe,
                    probabilite
                )

                st.download_button(
                    label="📥 Télécharger le rapport PDF",
                    data=rapport_pdf,
                    file_name="Anime_Prediction.pdf",
                    mime="application/pdf",
                    use_container_width=True
                )



            except Exception as e:

                st.error(f"Erreur : {e}")


# DASHBOARD - PERFORMANCES MACHINE LEARNING

if page == "Dashboard":

    st.divider()

    st.header("🧠 Performances des modèles Machine Learning")

    tab1, tab2, tab3 = st.tabs([
        "Classification",
        "Régression",
        "Clustering"
    ])

    # CLASSIFICATION

    with tab1:

        st.subheader("Comparaison des modèles de classification")

        fichier_classification = OUTPUT_DIR / "classification_results.csv"
        if fichier_classification.is_file():

            resultats_class = pd.read_csv(
                fichier_classification
            )

            metrique = st.selectbox(
                "Choisir une métrique",
                [
                    "F1 Macro CV",
                    "Accuracy",
                    "Balanced Accuracy",
                    "Precision",
                    "Recall",
                    "ROC AUC"
                ]
            )

            fig = px.bar(
                resultats_class.sort_values(metrique),
                x=metrique,
                y="Modele",
                orientation="h",
                color=metrique,
                color_continuous_scale="Purples",
                title=f"Comparaison selon {metrique}",
                template="plotly_dark"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.dataframe(
                resultats_class,
                use_container_width=True
            )

            st.success(
                "Meilleur modèle selon le F1 Macro CV : Random Forest"
            )

        else:

            st.warning(
                "Fichier classification_results.csv introuvable."
            )

    # REGRESSION

    with tab2:

        st.subheader("Comparaison des modèles de régression")

        fichier_regression = OUTPUT_DIR / "regression_results.csv"
        if fichier_regression.is_file():

            resultats_reg = pd.read_csv(
                fichier_regression
            )

            metrique_reg = st.selectbox(
                "Choisir une métrique de régression",
                ["MAE", "RMSE", "R2"]
            )

            fig = px.bar(
                resultats_reg,
                x="Modele",
                y=metrique_reg,
                color="Modele",
                title=f"Comparaison selon {metrique_reg}",
                template="plotly_dark"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.dataframe(
                resultats_reg,
                use_container_width=True
            )

            st.info(
                "Un MAE et un RMSE faibles sont préférables. "
                "Un R² élevé indique un meilleur ajustement."
            )

        else:

            st.warning(
                "Fichier regression_results.csv introuvable."
            )

    # CLUSTERING

    with tab3:

        st.subheader("Comparaison des méthodes de clustering")

        resultats_clustering = pd.DataFrame({
            "Methode": ["K-means", "CAH"],
            "Silhouette": [0.2035, 0.2593]
        })

        fig = px.bar(
            resultats_clustering,
            x="Methode",
            y="Silhouette",
            color="Methode",
            text="Silhouette",
            title="Comparaison des scores de silhouette",
            template="plotly_dark"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.dataframe(
            resultats_clustering,
            use_container_width=True
        )

        st.info(
            "La CAH obtient le meilleur score de silhouette "
            "sur l'échantillon étudié. Cependant, les scores "
            "restent faibles, indiquant une séparation limitée "
            "entre les groupes."
        )

    st.divider()

    st.subheader("🧪 Suivi des expériences")

    st.link_button(
        "Ouvrir MLflow",
        "http://localhost:5000"
    )
