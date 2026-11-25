import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
def prepare_data(filename):
    """Charger et préparer les données pour le modèle."""

    # 1. Charger le dataset
    df = pd.read_csv(filename)

    # 2. Supprimer les colonnes inutiles
    df = df.drop(columns=[
        "RowNumber",
        "CustomerId",
        "Surname",
        "Geography"
    ])

    # 3. Transformer Gender en nombres
    encoder = LabelEncoder()
    df["Gender"] = encoder.fit_transform(df["Gender"])

    # 4. Séparer les variables et la cible
    X = df.drop("Exited", axis=1)
    y = df["Exited"]

    # 5. Diviser les données
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=1
    )

    return X_train, X_test, y_train, y_test
def train_model(X_train, y_train):
    """Entraîner un modèle Random Forest."""

    # 1. Créer le modèle
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    # 2. Entraîner le modèle
    model.fit(X_train, y_train)

    print("Modèle entraîné avec succès !")

    # 3. Retourner le modèle entraîné
    return model
def evaluate_model(model, X_test, y_test):
    """Évaluer les performances du modèle."""

    # 1. Faire des prédictions
    y_pred = model.predict(X_test)

    # 2. Calculer l'accuracy
    accuracy = accuracy_score(y_test, y_pred)

    # 3. Afficher les résultats
    print("Accuracy :", accuracy * 100, "%")

    print("Matrice de confusion :")
    print(confusion_matrix(y_test, y_pred))

    print("Rapport de classification :")
    print(classification_report(y_test, y_pred))

    return accuracy
def save_model(model, filename="classifier.joblib"):
    """Sauvegarder le modèle entraîné."""

    joblib.dump(model, filename)

    print("Modèle sauvegardé :", filename)
def load_model(filename="classifier.joblib"):
    """Charger un modèle déjà sauvegardé."""

    model = joblib.load(filename)

    print("Modèle chargé :", filename)

    return model
