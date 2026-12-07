import pandas as pd


from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler, LabelEncoder

import joblib


# 1. Chargement des données
def load_data(data_path="Churn_Modelling.csv"):
    data = pd.read_csv(data_path)
    print("Data loaded successfully")
    return data


# 2. Préparation des données
def prepare_data(data_path="Churn_Modelling.csv"):

    # Charger les données
    data = load_data(data_path)

    # Création de l'encodeur
    encoder = LabelEncoder()

    # Suppression des colonnes inutiles
    data = data.drop(["Surname", "Geography"], axis=1)

    # Encodage de Gender
    data["Gender"] = encoder.fit_transform(data["Gender"])

    # Suppression des données manquantes
    data = data.dropna()

    # Séparation des variables X et y
    X = data.drop(["Exited", "RowNumber", "CustomerId"], axis=1)
    y = data["Exited"]

    # Division des données
    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=1
    )

    # Normalisation
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    # Sauvegarde du scaler
    joblib.dump(scaler, "scaler.joblib")

    print("Data prepared successfully")

    return x_train_scaled, x_test_scaled, y_train, y_test


# 3. Entraînement du modèle
def train_model(x_train, y_train):

    model = RandomForestClassifier(n_estimators=100, random_state=1)

    model.fit(x_train, y_train)

    print("Model trained successfully")

    return model


# 4. Évaluation du modèle
def evaluate_model(model, x_test, y_test):

    y_pred = model.predict(x_test)

    accuracy = accuracy_score(y_test, y_pred)

    print(f"Accuracy: {accuracy}")

    return accuracy


# 5. Sauvegarde du modèle
def save_model(model, model_path="model.joblib"):

    joblib.dump(model, model_path)

    print("Model saved successfully")


# 6. Chargement du modèle sauvegardé
def load_model(model_path="model.joblib"):

    model = joblib.load(model_path)

    print("Model loaded successfully")

    return model


# 7. Prédiction
def predict(model, scaler, features):

    columns = [
        "CreditScore",
        "Gender",
        "Age",
        "Tenure",
        "Balance",
        "NumOfProducts",
        "HasCrCard",
        "IsActiveMember",
        "EstimatedSalary",
    ]

    data = pd.DataFrame([features], columns=columns)

    data_scaled = scaler.transform(data)

    prediction = model.predict(data_scaled)

    return int(prediction[0])
