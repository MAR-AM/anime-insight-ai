# Anime Insight AI

Projet de machine learning sur les anime de MyAnimeList, réalisé à la FSSM de l’Université Cadi Ayyad. L’application Streamlit permet d’explorer le catalogue, d’estimer des notes et de trouver des anime similaires.

## Fonctionnalités

- **Catalogue** avec recherche par titre et filtres par genre, type, note, année et studio.
- **Classification** de l’appréciation selon le seuil de 7 sur 10 et **régression** pour estimer la note.
- **Prédiction personnalisée** à partir des caractéristiques d’un anime, avec rapport PDF téléchargeable.
- **Recommandations** par similarité cosinus sur les caractéristiques du catalogue.
- **Tableau de bord** pour comparer les modèles de classification, de régression et de clustering. Le notebook enregistre les expériences dans MLflow.

## Installation

Depuis la racine du projet, avec Python 3.11 ou 3.12 :

```bash
python -m venv .venv
```

Activez l’environnement avec `.\.venv\Scripts\Activate.ps1` sous PowerShell ou `source .venv/bin/activate` sous macOS et Linux. Installez ensuite les dépendances :

```bash
python -m pip install -r requirements-notebook.txt
```

`requirements.txt` suffit pour lancer Streamlit si vous disposez déjà d'un modèle compatible généré par le projet.

### Données et entraînement

1. Téléchargez `anime-dataset-2023.csv` depuis [MyAnimeList Dataset sur Kaggle](https://www.kaggle.com/datasets/dbdmobile/myanimelist-dataset) et placez-le dans `data/`.
2. Lancez `python -m jupyter lab`, ouvrez `Anime_ML.ipynb` et exécutez les cellules dans l’ordre. La recherche d’hyperparamètres peut prendre du temps.
3. La section 16 exporte `models/anime_models.pkl`, qui contient les pipelines entraînés et les données nécessaires à l’application. Le notebook exporte aussi les tableaux de résultats dans `outputs/`.

Le jeu de données brut, le modèle généré et les fichiers locaux de MLflow sont exclus de Git. Utilisez un modèle généré avec la même version de Python et les mêmes dépendances que l’application, et chargez uniquement un fichier pickle issu d’une source de confiance.

### Lancer l’application

```bash
python -m streamlit run app.py
```

Streamlit affiche l’adresse locale dans le terminal, généralement [localhost:8501](http://localhost:8501).

Après l’exécution du notebook, vous pouvez lancer l’interface de suivi dans un second terminal avec le même environnement Python :

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Résultats

| Tâche | Modèle | Métriques |
| --- | --- | --- |
| Classification | Random Forest | F1 macro CV 0,7976 · Accuracy CV 0,8344 · ROC AUC CV 0,8919 |
| Régression | Random Forest Regressor | MAE CV 0,4304 · RMSE CV 0,5703 · R² CV 0,6207 |

Les tableaux complets sont disponibles dans [classification_results.csv](outputs/classification_results.csv) et [regression_results.csv](outputs/regression_results.csv). Pour le clustering, le notebook compare K-means et la classification ascendante hiérarchique après réduction dimensionnelle.

## Structure

| Fichier | Rôle |
| --- | --- |
| [Anime_ML.ipynb](Anime_ML.ipynb) | Exploration, préparation, entraînement, évaluation et export des modèles |
| [app.py](app.py) | Interface Streamlit |
| [outputs/](outputs/) | Résultats de classification et de régression |
| [requirements.txt](requirements.txt) | Dépendances de l’application |
| [requirements-notebook.txt](requirements-notebook.txt) | Dépendances supplémentaires pour l’entraînement et le suivi |

## Auteurs

**Marieme AMZIL** et **Mustapha ELAABDANI**

Masters ISI et SMA · Université Cadi Ayyad · Faculté des Sciences Semlalia
